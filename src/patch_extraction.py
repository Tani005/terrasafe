import os
import numpy as np
from PIL import Image

#patch size - 128 X 128, drop if less than 50% , 20% bigrock - hazard threshold
def extract_patches(label_dir, patch_size=128, stride = 128, min_labeled_frac=0.5, hazard_threshold=0.20):
  results = []

  #loops through every file that isnt .png, just incase there are other file types
  for fname in os.listdir(label_dir):
    if not fname.endswith('.png'):
      continue

    #open one lable image and convert it to numpy array. h,w grabs height and width in pixels
    img = np.array(Image.open(os.path.join(label_dir, fname)))
    h, w = img.shape[:2]

    #patch-cutting step
    for r in range(0,h-patch_size + 1, stride):
      for c in range(0, w - patch_size + 1, stride):
        patch = img[r:r+patch_size, c:c+patch_size]

        #drop if under 50% labeled
        labeled_mask = patch != 255
        labeled_frac = labeled_mask.sum() / patch.size
        if labeled_frac < min_labeled_frac:
          continue

        #pull out just the actual labeled pixel values from this patch and count the numbers

        labeled_pixels = patch[labeled_mask]
        n_labeled = len(labeled_pixels)

        #this counts what frac of labeled pixels in this patch are big rock.

        big_rock_frac = (labeled_pixels == 3).sum() / n_labeled
        if big_rock_frac >= hazard_threshold:
          label = 'hazard'
        else:
          vals, counts = np.unique(labeled_pixels, return_counts= True)
          majority_class = vals[np.argmax(counts)]
          label = {0:'safe', 1:'caution', 2:'caution', 3:'hazard'}[majority_class]

        results.append((fname,r,c ,label))
  return results


# used for pulling patches from our sol-aware train/validation split, since both
# splits come from files sitting in the same folder (train_dir)

def extract_patches_from_list(file_list, label_dir, patch_size=128, stride=128, min_labeled_frac=0.5, hazard_threshold=0.20):
  results = []

  # loop through only the filenames we were given, not every file in the folder
  for fname in file_list:

    # open one label image and convert it to a numpy array. h,w grabs height and width in pixels
    img = np.array(Image.open(os.path.join(label_dir, fname)))
    h, w = img.shape[:2]

    # patch-cutting step
    for r in range(0, h - patch_size + 1, stride):
      for c in range(0, w - patch_size + 1, stride):
        patch = img[r:r+patch_size, c:c+patch_size]

        # drop if under 50% labeled
        labeled_mask = patch != 255
        labeled_frac = labeled_mask.sum() / patch.size
        if labeled_frac < min_labeled_frac:
          continue

        # pull out just the actual labeled pixel values from this patch and count them
        labeled_pixels = patch[labeled_mask]
        n_labeled = len(labeled_pixels)

        # this counts what fraction of labeled pixels in this patch are big rock
        big_rock_frac = (labeled_pixels == 3).sum() / n_labeled
        if big_rock_frac >= hazard_threshold:
          label = 'hazard'
        else:
          # fallback: majority vote among whatever labeled classes are present
          vals, counts = np.unique(labeled_pixels, return_counts=True)
          majority_class = vals[np.argmax(counts)]
          label = {0: 'safe', 1: 'caution', 2: 'caution', 3: 'hazard'}[majority_class]

        results.append((fname, r, c, label))

  return results