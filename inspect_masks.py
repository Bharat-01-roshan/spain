
import os
import numpy as np
import SimpleITK as sitk

masks_dir = r"D:\main content\Spine-Segmentation\New folder\masks\masks"

def inspect_mask(mask_name):
    mask_path = os.path.join(masks_dir, mask_name)
    if not os.path.exists(mask_path):
        print(f"Mask {mask_name} not found.")
        return
    
    mask = sitk.ReadImage(mask_path)
    mask_data = sitk.GetArrayFromImage(mask)
    
    unique_labels = np.unique(mask_data)
    print(f"Unique labels in {mask_name}: {unique_labels}")
    
    # Check if labels are grouped (e.g., 1-10 are vertebrae, 11-20 are discs)
    # Usually in these datasets:
    # 0: Background
    # 1, 2, 3...: Vertebrae
    # 101, 102, 103...: Discs (or vice versa)
    
if __name__ == "__main__":
    # Inspect a few masks
    inspect_mask("1_t2.mha")
    inspect_mask("11_t2_SPACE.mha")
    inspect_mask("100_t1.mha")
