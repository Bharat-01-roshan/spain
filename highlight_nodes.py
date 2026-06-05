
import os
import numpy as np
import SimpleITK as sitk
import matplotlib.pyplot as plt

# Paths
base_dir = r"D:\main content\Spine-Segmentation\New folder"
images_dir = os.path.join(base_dir, "images", "images")
masks_dir = os.path.join(base_dir, "masks", "masks")

def highlight_nodes(patient_id, seq="t2"):
    img_name = f"{patient_id}_{seq}.mha"
    img_path = os.path.join(images_dir, img_name)
    mask_path = os.path.join(masks_dir, img_name)
    
    if not os.path.exists(img_path) or not os.path.exists(mask_path):
        print(f"Files not found for patient {patient_id} {seq}")
        return
    
    # Load data
    img_data = sitk.GetArrayFromImage(sitk.ReadImage(img_path))
    mask_data = sitk.GetArrayFromImage(sitk.ReadImage(mask_path))
    
    # Detect orientation
    shape = img_data.shape
    slice_dim = np.argmin(shape)
    mid_slice = shape[slice_dim] // 2
    
    def get_slice(data, dim, idx):
        if dim == 0: return data[idx, :, :]
        if dim == 1: return data[:, idx, :]
        if dim == 2: return data[:, :, idx]
        return data[idx]

    img_slice = get_slice(img_data, slice_dim, mid_slice)
    mask_slice = get_slice(mask_data, slice_dim, mid_slice)
    
    # ISOLATE NODES (Labels 201-208 are typically Discs/Nodes)
    # We create a binary mask where labels >= 201 are 1, everything else is 0
    node_mask = np.where(mask_slice >= 200, 1, 0)
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 6))
    
    # Raw Image
    axes[0].imshow(img_slice, cmap='gray')
    axes[0].set_title(f"Patient {patient_id} - Original MRI")
    axes[0].axis('off')
    
    # Highlighted Nodes Only
    axes[1].imshow(img_slice, cmap='gray')
    # Use a bright color (like cyan) for the nodes
    masked_nodes = np.ma.masked_where(node_mask == 0, node_mask)
    axes[1].imshow(masked_nodes, cmap='spring', alpha=0.8)
    axes[1].set_title(f"Patient {patient_id} - Highlighted Spine Nodes (Discs)")
    axes[1].axis('off')
    
    plt.tight_layout()
    plt.savefig(f"spine_nodes_highlighted_{patient_id}.png")
    print(f"Saved 'nodes-only' highlight to spine_nodes_highlighted_{patient_id}.png")

if __name__ == "__main__":
    highlight_nodes(1, "t2")
    highlight_nodes(11, "t2_SPACE")
