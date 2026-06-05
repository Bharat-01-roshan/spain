
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np

class UNet(nn.Module):
    """
    U-Net architecture for Full Spine Detection (Vertebrae and Discs).
    out_channels=3: 
    - Class 0: Background
    - Class 1: Vertebrae (Labels 1-8)
    - Class 2: Discs/Nodes (Labels 201-208)
    """
    def __init__(self, in_channels=1, out_channels=3):
        super(UNet, self).__init__()

        def conv_block(in_ch, out_ch):
            return nn.Sequential(
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True),
                nn.Conv2d(out_ch, out_ch, kernel_size=3, padding=1),
                nn.BatchNorm2d(out_ch),
                nn.ReLU(inplace=True)
            )

        self.enc1 = conv_block(in_channels, 64)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.enc2 = conv_block(64, 128)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.enc3 = conv_block(128, 256)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        
        self.bottleneck = conv_block(256, 512)
        
        self.up3 = nn.ConvTranspose2d(512, 256, kernel_size=2, stride=2)
        self.dec3 = conv_block(512, 256)
        
        self.up2 = nn.ConvTranspose2d(256, 128, kernel_size=2, stride=2)
        self.dec2 = conv_block(256, 128)
        
        self.up1 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec1 = conv_block(128, 64)
        
        # Final layer: Softmax for multi-class prediction
        self.final = nn.Conv2d(64, out_channels, kernel_size=1)

    def forward(self, x):
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool1(e1))
        e3 = self.enc3(self.pool2(e2))
        b = self.bottleneck(self.pool3(e3))
        
        d3 = self.up3(b)
        d3 = torch.cat((d3, e3), dim=1)
        d3 = self.dec3(d3)
        
        d2 = self.up2(d3)
        d2 = torch.cat((d2, e2), dim=1)
        d2 = self.dec2(d2)
        
        d1 = self.up1(d2)
        d1 = torch.cat((d1, e1), dim=1)
        d1 = self.dec1(d1)
        
        # Using LogSoftmax for NLLLoss or CrossEntropyLoss
        return F.log_softmax(self.final(d1), dim=1)

def preprocess_mask(mask_data):
    """
    Converts raw mask labels into model-ready classes.
    0 -> Background
    1-100 -> Vertebrae (Class 1)
    101+ -> Discs (Class 2)
    """
    processed = np.zeros_like(mask_data)
    processed[(mask_data > 0) & (mask_data < 100)] = 1
    processed[mask_data >= 100] = 2
    return processed

if __name__ == "__main__":
    # Create the multi-class model
    model = UNet(in_channels=1, out_channels=3)
    print("Multi-Class Spine Detection Model (U-Net) initialized.")
    print("Classes: [0: Background, 1: Vertebrae, 2: Discs/Nodes]")
    
    dummy_input = torch.randn(1, 1, 256, 256)
    output = model(dummy_input)
    print(f"Input shape: {dummy_input.shape}")
    print(f"Output shape (classes): {output.shape}")
