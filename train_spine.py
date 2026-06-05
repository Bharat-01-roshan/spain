
import os
import glob
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
import SimpleITK as sitk
from spine_model import UNet, preprocess_mask

# --- CONFIGURATION ---
BASE_DIR = r"D:\main content\Spine-Segmentation\New folder"
IMAGES_DIR = os.path.join(BASE_DIR, "images", "images")
MASKS_DIR = os.path.join(BASE_DIR, "masks", "masks")
BATCH_SIZE = 8
EPOCHS = 10
LEARNING_RATE = 1e-4
VAL_SPLIT = 0.2  # 20% for evaluation
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def dice_coeff(pred, target, num_classes=3):
    """Calculates the Dice Coefficient for multi-class segmentation."""
    dice = 0
    # Ignore background (class 0) for clinical metric
    for cls in range(1, num_classes):
        p = (pred == cls).float()
        t = (target == cls).float()
        inter = (p * t).sum()
        union = p.sum() + t.sum()
        dice += (2. * inter + 1e-7) / (union + 1e-7)
    return dice / (num_classes - 1)

class SpineDataset(Dataset):
    def __init__(self, images_dir, masks_dir):
        # Find all images that have a corresponding mask
        img_files = glob.glob(os.path.join(images_dir, "*.mha"))
        self.samples = []
        
        for img_path in img_files:
            mask_path = os.path.join(masks_dir, os.path.basename(img_path))
            if os.path.exists(mask_path):
                self.samples.append((img_path, mask_path))
        
        print(f"Dataset found {len(self.samples)} patient scans.")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        img_path, mask_path = self.samples[idx]
        
        # Load 3D volumes
        img_sitk = sitk.ReadImage(img_path)
        mask_sitk = sitk.ReadImage(mask_path)
        
        img_data = sitk.GetArrayFromImage(img_sitk).astype(np.float32)
        mask_data = sitk.GetArrayFromImage(mask_sitk)
        
        # Pick the middle slice
        slice_dim = np.argmin(img_data.shape)
        mid_idx = img_data.shape[slice_dim] // 2
        
        if slice_dim == 0:
            img_slice = img_data[mid_idx, :, :]
            mask_slice = mask_data[mid_idx, :, :]
        elif slice_dim == 1:
            img_slice = img_data[:, mid_idx, :]
            mask_slice = mask_data[:, mid_idx, :]
        else:
            img_slice = img_data[:, :, mid_idx]
            mask_slice = mask_data[:, :, mid_idx]

        # Preprocess
        img_slice = (img_slice - np.min(img_slice)) / (np.max(img_slice) - np.min(img_slice) + 1e-7)
        mask_slice = preprocess_mask(mask_slice)
        
        def pad_or_crop(array, target_shape=(256, 256)):
            # Explicitly set dtype to float32 to avoid 'double' type errors in PyTorch
            res = np.zeros(target_shape, dtype=np.float32)
            h, w = array.shape
            th, tw = target_shape
            sh, sw = min(h, th), min(w, tw)
            res[:sh, :sw] = array[:sh, :sw]
            return res

        img_slice = pad_or_crop(img_slice)
        mask_slice = pad_or_crop(mask_slice).astype(np.int64)

        img_tensor = torch.from_numpy(img_slice).unsqueeze(0)
        mask_tensor = torch.from_numpy(mask_slice)
        
        return img_tensor, mask_tensor

def train():
    print(f"Using device: {DEVICE}")
    
    # 1. Data Splitting
    full_dataset = SpineDataset(IMAGES_DIR, MASKS_DIR)
    val_size = int(len(full_dataset) * VAL_SPLIT)
    train_size = len(full_dataset) - val_size
    train_dataset, val_dataset = random_split(full_dataset, [train_size, val_size])
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    print(f"Training on {train_size} scans, Evaluating on {val_size} scans.")

    # 2. Model, Loss, Optimizer
    model = UNet(in_channels=1, out_channels=3).to(DEVICE)
    criterion = nn.NLLLoss()
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    best_val_loss = float('inf')

    # 3. Training & Evaluation Loop
    for epoch in range(EPOCHS):
        # --- TRAINING PHASE ---
        model.train()
        train_loss = 0
        for images, masks in train_loader:
            images, masks = images.to(DEVICE), masks.to(DEVICE)
            optimizer.zero_grad()
            outputs = model(images)
            loss = criterion(outputs, masks)
            loss.backward()
            optimizer.step()
            train_loss += loss.item()
        
        # --- EVALUATION PHASE ---
        model.eval()
        val_loss = 0
        val_dice = 0
        with torch.no_grad():
            for images, masks in val_loader:
                images, masks = images.to(DEVICE), masks.to(DEVICE)
                outputs = model(images)
                
                loss = criterion(outputs, masks)
                val_loss += loss.item()
                
                # Calculate metrics
                preds = torch.argmax(outputs, dim=1)
                val_dice += dice_coeff(preds, masks)
        
        avg_train_loss = train_loss / len(train_loader)
        avg_val_loss = val_loss / len(val_loader)
        avg_val_dice = val_dice / len(val_loader)
        
        print(f"Epoch [{epoch+1}/{EPOCHS}]")
        print(f"  Train Loss: {avg_train_loss:.4f}")
        print(f"  Val Loss:   {avg_val_loss:.4f} | Val Dice: {avg_val_dice:.4f}")
        
        # Save Best Model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), "best_spine_model.pth")
            print("  *** New best model saved! ***")
    
    print("\nTraining complete. Best model is saved as 'best_spine_model.pth'")

if __name__ == "__main__":
    train()
