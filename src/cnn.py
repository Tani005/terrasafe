"""A compact CNN on raw patches, behind the interface the evaluation protocols expect.

The proposal's third model: four convolutional blocks, global average pooling
and one linear layer, trained from scratch on the 128 x 128 grayscale patch.
``CnnModel`` has ``fit(X, y)``, ``predict_proba(X)`` and ``classes_``, so it
goes through ``classical.run_split``, ``run_cv`` and ``run_forward`` and through
the sensitivity harness exactly like logistic regression and the forest: the
same folds, thresholds and intervals. ``X`` is a uint8 array ``[n, H, W]``.

Class imbalance is handled as the proposal says: the loss weights each class
inversely to its frequency, and hazard patches are drawn more often than the
others during training. Both are tempered (square root for the weights, a
fixed factor for the oversampling), because the full inverse frequency of a 1%
class makes training unstable.

PyTorch is needed only here. Nothing else in the project imports it.
"""
from __future__ import annotations

import math
import sys
import time
import warnings

import numpy as np
import torch
from threadpoolctl import threadpool_info
from torch import nn

DEFAULT_WIDTHS = (32, 64, 128, 128)


def pick_device(device: str | None = None) -> torch.device:
    """The device to train on: the one asked for, else Apple's GPU, CUDA or the CPU, in that order."""
    if device is not None:
        return torch.device(device)
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def keep_cpu_safe(device: torch.device) -> None:
    """On macOS, hold PyTorch to one CPU thread when a second OpenMP runtime is loaded in this process.

    Anaconda's scikit-learn and the PyTorch wheel each bring their own OpenMP
    library on macOS. Once both are loaded, any PyTorch operation that runs on
    several CPU threads (a convolution, a large tensor copy or fill) crashes
    the interpreter: a segmentation fault, with no Python error. One thread is
    slower and safe. Training on a GPU is not affected. Other platforms are
    left alone: we have seen the crash on macOS only.
    """
    if sys.platform != "darwin" or device.type != "cpu" or torch.get_num_threads() == 1:
        return
    runtimes = {pool.get("filepath") for pool in threadpool_info() if pool.get("user_api") == "openmp"}
    if len(runtimes) > 1:
        warnings.warn("two OpenMP runtimes are loaded (scikit-learn's and PyTorch's); running PyTorch on one CPU "
                      "thread, because several threads crash in this setup", RuntimeWarning, stacklevel=3)
        torch.set_num_threads(1)


class PatchNet(nn.Module):
    """Four blocks of 3 x 3 convolution, batch normalization and ReLU; then the mean over space and a linear layer.

    The first convolution has stride 2 and each later block starts with a
    2 x 2 max pooling, so a 128 x 128 patch is 8 x 8 when it is averaged.
    """

    def __init__(self, n_classes: int, widths=DEFAULT_WIDTHS):
        super().__init__()
        layers, channels = [], 1
        for i, width in enumerate(widths):
            if i > 0:
                layers.append(nn.MaxPool2d(2))
            layers += [nn.Conv2d(channels, width, 3, stride=2 if i == 0 else 1, padding=1, bias=False),
                       nn.BatchNorm2d(width), nn.ReLU(inplace=True)]
            channels = width
        self.features = nn.Sequential(*layers)
        self.head = nn.Linear(channels, n_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.features(x).mean(dim=(2, 3)))


def count_parameters(module: nn.Module) -> int:
    return int(sum(p.numel() for p in module.parameters()))


def count_macs(module: nn.Module, patch_size: int = 128) -> int:
    """Multiply-accumulates of one forward pass on one patch: those of the convolutions and the linear layer."""
    macs = 0

    def conv_hook(layer, _inputs, output):
        nonlocal macs
        kernel = layer.kernel_size[0] * layer.kernel_size[1] * layer.in_channels // layer.groups
        macs += kernel * layer.out_channels * output.shape[2] * output.shape[3]

    def linear_hook(layer, _inputs, _output):
        nonlocal macs
        macs += layer.in_features * layer.out_features

    hooks = [m.register_forward_hook(conv_hook) for m in module.modules() if isinstance(m, nn.Conv2d)]
    hooks += [m.register_forward_hook(linear_hook) for m in module.modules() if isinstance(m, nn.Linear)]
    was_training = module.training
    module.eval()
    try:
        device = next(module.parameters()).device
        keep_cpu_safe(device)
        with torch.no_grad():
            module(torch.zeros(1, 1, patch_size, patch_size, device=device))
    finally:
        for hook in hooks:
            hook.remove()
        module.train(was_training)
    return int(macs)


class CnnModel:
    """The CNN as an estimator: ``fit`` trains from scratch, ``predict_proba`` returns softmax probabilities.

    ``hazard_oversample`` is how many times more often a patch of the last
    class (big rock, or hazard at tier level) is drawn than any other patch.
    An epoch is ``len(X)`` draws with replacement, rounded up to whole batches:
    oversampling changes the mix of an epoch, not its length, so the extra
    hazard draws take the place of other patches.
    """

    def __init__(self, epochs: int = 6, batch_size: int = 256, lr: float = 2e-3, weight_decay: float = 1e-4,
                 widths=DEFAULT_WIDTHS, hazard_oversample: float = 5.0, flip: bool = True, seed: int = 0,
                 device: str | None = None, verbose: bool = False):
        self.epochs, self.batch_size, self.lr, self.weight_decay = epochs, batch_size, lr, weight_decay
        self.widths, self.hazard_oversample, self.flip = tuple(widths), hazard_oversample, flip
        self.seed, self.device, self.verbose = seed, device, verbose

    # -- pixels to tensors ---------------------------------------------------------------------
    def _batch(self, X, rows, device) -> torch.Tensor:
        """Rows of a uint8 ``[n, H, W]`` array as a normalized float batch ``[k, 1, H, W]`` on ``device``."""
        pixels = torch.from_numpy(np.ascontiguousarray(X[rows])).to(device)
        return (((pixels.float() / 255.0) - self.mean_) / self.std_).unsqueeze(1)

    def fit(self, X, y):
        X, y = np.asarray(X), np.asarray(y)
        if X.ndim != 3 or X.dtype != np.uint8:
            raise ValueError(f"X must be uint8 [n, height, width] patches, got {X.dtype} {X.shape}")
        if len(X) != len(y) or len(X) == 0:
            raise ValueError("X and y must have the same, non-zero number of rows")
        torch.manual_seed(self.seed)
        rng = np.random.default_rng(self.seed)
        device = pick_device(self.device)
        keep_cpu_safe(device)
        self.classes_ = np.unique(y)
        target = np.searchsorted(self.classes_, y)
        n_classes = len(self.classes_)

        sample = X[rng.choice(len(X), size=min(len(X), 4096), replace=False)].astype(np.float32) / 255.0
        self.mean_, self.std_ = float(sample.mean()), float(max(sample.std(), 1e-3))

        # Hazard is the last class. It is drawn `hazard_oversample` times as often; the loss weights are the
        # square root of the inverse frequencies under that sampling.
        draw = np.ones(len(X))
        if n_classes > 1:
            draw[target == n_classes - 1] = self.hazard_oversample
        draw /= draw.sum()
        frequency = np.array([draw[target == k].sum() for k in range(n_classes)])
        weights = 1.0 / np.sqrt(frequency)
        weights = torch.tensor(weights / weights.mean(), dtype=torch.float32, device=device)

        net = PatchNet(n_classes, self.widths).to(device)
        steps = max(1, math.ceil(len(X) / self.batch_size))
        optimizer = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=self.weight_decay)
        schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=self.lr, total_steps=self.epochs * steps)
        loss_fn = nn.CrossEntropyLoss(weight=weights)
        labels_all = torch.from_numpy(target.astype(np.int64))
        self.history_ = []
        net.train()
        for epoch in range(self.epochs):
            started, total, seen = time.perf_counter(), 0.0, 0
            order = rng.choice(len(X), size=steps * self.batch_size, replace=True, p=draw)
            for step in range(steps):
                rows = np.sort(order[step * self.batch_size:(step + 1) * self.batch_size])  # sorted: kinder to a memory map
                batch = self._batch(X, rows, device)
                if self.flip and rng.random() < 0.5:
                    batch = batch.flip(3)  # left-right; up-down would put the sky below the ground
                loss = loss_fn(net(batch), labels_all[rows].to(device))
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                schedule.step()
                total, seen = total + float(loss.detach()) * len(rows), seen + len(rows)
            self.history_.append({"epoch": epoch + 1, "loss": total / seen, "seconds": time.perf_counter() - started})
            if self.verbose:
                print(f"    epoch {epoch + 1}/{self.epochs}  loss {total / seen:.4f}  "
                      f"{time.perf_counter() - started:.0f} s", flush=True)
        self.net_ = net.eval()
        self.n_parameters = count_parameters(net)
        return self

    def predict_proba(self, X, batch_size: int = 2048) -> np.ndarray:
        X = np.asarray(X)
        if X.ndim != 3:
            raise ValueError(f"X must be [n, height, width] patches, got shape {X.shape}")
        device = next(self.net_.parameters()).device
        keep_cpu_safe(device)
        out = np.empty((len(X), len(self.classes_)), dtype=np.float64)
        with torch.no_grad():
            for start in range(0, len(X), batch_size):
                rows = np.arange(start, min(start + batch_size, len(X)))
                logits = self.net_(self._batch(X, rows, device))
                out[rows] = torch.softmax(logits.double() if device.type != "mps" else logits, dim=1).cpu().numpy()
        return out / out.sum(axis=1, keepdims=True)

    # A fitted model pickles as plain arrays on the CPU, so a result can record its size.
    def __getstate__(self):
        state = dict(self.__dict__)
        if "net_" in state:
            keep_cpu_safe(torch.device("cpu"))  # whoever copies or unpickles these tensors does it on the CPU
            state["net_"] = {key: value.cpu() for key, value in state["net_"].state_dict().items()}
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        if "net_" in state:
            keep_cpu_safe(torch.device("cpu"))
            net = PatchNet(len(self.classes_), self.widths)
            net.load_state_dict(state["net_"])
            self.net_ = net.eval()
