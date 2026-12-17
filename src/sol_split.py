import re
import random
import os

def extract_sclk(fname):
    match = re.search(r'N[LR][AB]_(\d+)', fname)
    if match:
        return int(match.group(1))
    return None



def sol_aware_split(train_dir, n_windows=40, val_fraction=0.2, seed=42):
    # Get all training filenames with their SCLK values
    train_files = [f for f in os.listdir(train_dir) if f.endswith('.png')]
    file_sclk_pairs = [(f, extract_sclk(f)) for f in train_files]
    file_sclk_pairs = [pair for pair in file_sclk_pairs if pair[1] is not None]  # drop any that failed to parse

    # Sort by SCLK (chronological order)
    file_sclk_pairs.sort(key=lambda x: x[1])
    sorted_files = [f for f, sclk in file_sclk_pairs]

    # Divide into windows, ensuring every image is included
    total_images = len(sorted_files)
    base_size = total_images // n_windows
    remainder = total_images % n_windows

    windows = []
    idx = 0
    for i in range(n_windows):
        # give the first `remainder` windows one extra image, so nothing gets dropped
        size = base_size + (1 if i < remainder else 0)
        windows.append(sorted_files[idx:idx+size])
        idx += size

    print(f"Total images across all windows: {sum(len(w) for w in windows)}")  # should equal total_images exactly

    # Randomly assign whole windows to train/validation
    window_indices = list(range(n_windows))
    random.seed(seed)
    random.shuffle(window_indices)

    n_val_windows = int(n_windows * val_fraction)
    val_window_indices = set(window_indices[:n_val_windows])

    train_split_files = []
    val_split_files = []
    for i, window in enumerate(windows):
        if i in val_window_indices:
            val_split_files.extend(window)
        else:
            train_split_files.extend(window)

    print(f"Train split: {len(train_split_files)} images")
    print(f"Validation split: {len(val_split_files)} images")

    return train_split_files, val_split_files

