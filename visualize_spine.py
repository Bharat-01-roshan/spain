
import os
import pandas as pd
import numpy as np
import SimpleITK as sitk
import matplotlib.pyplot as plt

# Paths
base_dir = r"D:\main content\Spine-Segmentation\New folder"
images_dir = os.path.join(base_dir, "images", "images")
masks_dir = os.path.join(base_dir, "masks", "masks")
overview_path = os.path.join(base_dir, "overview (1).csv")
gradings_path = os.path.join(base_dir, "radiological_gradings (1).csv")

def load_mha(file_path):
    image = sitk.ReadImage(file_path)
    return sitk.GetArrayFromImage(image)

def visualize_patient(patient_id, seq="t2"):
    img_name = f"{patient_id}_{seq}.mha"
    img_path = os.path.join(images_dir, img_name)
    mask_path = os.path.join(masks_dir, img_name)
    
    if not os.path.exists(img_path) or not os.path.exists(mask_path):
        print(f"Files not found for patient {patient_id} {seq}")
        return
    
    sitk_img = sitk.ReadImage(img_path)
    img_data = sitk.GetArrayFromImage(sitk_img)
    mask_data = load_mha(mask_path)
    
    print(f"Image shape (numpy): {img_data.shape}")
    print(f"Image size (sitk): {sitk_img.GetSize()}")
    
    # SimpleITK GetSize returns (x, y, z)
    # Numpy array from SITK is (z, y, x)
    # If shape is (578, 448, 50), it means z=578, y=448, x=50.
    # This is very weird for a 2D scan. 
    # Let's try to detect which dimension is smallest and assume it's the slice dimension.
    
    shape = img_data.shape
    slice_dim = np.argmin(shape)
    num_slices = shape[slice_dim]
    print(f"Detected slice dimension: {slice_dim} with {num_slices} slices")
    
    mid_slice = num_slices // 2
    
    def get_slice(data, dim, idx):
        if dim == 0: return data[idx, :, :]
        if dim == 1: return data[:, idx, :]
        if dim == 2: return data[:, :, idx]
        return data[idx]

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    
    img_slice = get_slice(img_data, slice_dim, mid_slice)
    mask_slice = get_slice(mask_data, slice_dim, mid_slice)
    
    axes[0].imshow(img_slice, cmap='gray')
    axes[0].set_title(f"Patient {patient_id} {seq} - Image (Slice {mid_slice})")
    axes[0].axis('off')
    
    axes[1].imshow(mask_slice, cmap='jet')
    axes[1].set_title(f"Patient {patient_id} {seq} - Mask")
    axes[1].axis('off')
    
    # Overlay
    axes[2].imshow(img_slice, cmap='gray')
    masked_mask = np.ma.masked_where(mask_slice == 0, mask_slice)
    axes[2].imshow(masked_mask, cmap='jet', alpha=0.5)
    axes[2].set_title(f"Patient {patient_id} {seq} - Overlay")
    axes[2].axis('off')
    
    plt.tight_layout()
    plt.savefig(f"spine_visualization_{patient_id}_{seq}.png")
    print(f"Saved visualization to spine_visualization_{patient_id}_{seq}.png")

    # Load gradings
    gradings = pd.read_csv(gradings_path)
    patient_gradings = gradings[gradings['Patient'] == patient_id]
    print("\nRadiological Gradings for Patient", patient_id)
    print(patient_gradings.to_string(index=False))

if __name__ == "__main__":
    visualize_patient(1, "t2")
    visualize_patient(11, "t2_SPACE")
