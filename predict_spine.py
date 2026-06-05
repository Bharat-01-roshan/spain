
import os
import torch
import numpy as np
import SimpleITK as sitk
import matplotlib.pyplot as plt
from spine_model import UNet, preprocess_mask
from train_spine import SpineDataset, IMAGES_DIR, MASKS_DIR, VAL_SPLIT
from torch.utils.data import DataLoader, random_split

# --- CONFIGURATION ---
MODEL_PATH = r"D:\main content\Spine-Segmentation\New folder\best_spine_model.pth"
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def visualize_prediction(model, dataset, indices, save_prefix="prediction"):
    model.eval()
    
    with torch.no_grad():
        for i, idx in enumerate(indices):
            image, mask = dataset[idx]
            # Add batch dimension: (1, 1, 256, 256)
            input_tensor = image.unsqueeze(0).to(DEVICE)
            
            # Get prediction
            output = model(input_tensor)
            # output is LogSoftmax, use argmax to get class index
            pred = torch.argmax(output, dim=1).squeeze(0).cpu().numpy()
            
            image_np = image.squeeze(0).numpy()
            mask_np = mask.numpy()
            
            # Create Plot
            fig, axes = plt.subplots(1, 3, figsize=(18, 6))
            
            # 1. Original Image
            axes[0].imshow(image_np, cmap='gray')
            axes[0].set_title(f"Example {i+1}: Original MRI")
            axes[0].axis('off')
            
            # 2. Ground Truth (What the doctor labeled)
            axes[1].imshow(image_np, cmap='gray')
            masked_gt = np.ma.masked_where(mask_np == 0, mask_np)
            axes[1].imshow(masked_gt, cmap='jet', alpha=0.6)
            axes[1].set_title("Ground Truth Mask")
            axes[1].axis('off')
            
            # 3. AI Prediction (What the model detected)
            axes[2].imshow(image_np, cmap='gray')
            masked_pred = np.ma.masked_where(pred == 0, pred)
            axes[2].imshow(masked_pred, cmap='jet', alpha=0.6)
            axes[2].set_title("AI Predicted Detection")
            axes[2].axis('off')
            
            plt.tight_layout()
            save_path = f"{save_prefix}_{i+1}.png"
            plt.savefig(save_path)
            print(f"Saved visualization: {save_path}")

def main():
    if not os.path.exists(MODEL_PATH):
        print(f"Error: {MODEL_PATH} not found. Please train the model first.")
        return

    print(f"Loading model from {MODEL_PATH}...")
    model = UNet(in_channels=1, out_channels=3).to(DEVICE)
    model.load_state_dict(torch.load(MODEL_PATH, map_location=DEVICE))
    
    # Load dataset and get the same validation split
    full_dataset = SpineDataset(IMAGES_DIR, MASKS_DIR)
    val_size = int(len(full_dataset) * VAL_SPLIT)
    train_size = len(full_dataset) - val_size
    # Set seed for reproducibility so we get the same "hidden" evaluation data
    torch.manual_seed(42)
    _, val_dataset = random_split(full_dataset, [train_size, val_size])
    
    print(f"Selecting 3 examples from the {val_size} evaluation scans...")
    # Select 3 examples from the validation set
    indices = [0, len(val_dataset)//2, len(val_dataset)-1]
    
    visualize_prediction(model, val_dataset, indices)
    print("\nInference complete! Check the 'prediction_x.png' files to see the results.")

if __name__ == "__main__":
    main()
