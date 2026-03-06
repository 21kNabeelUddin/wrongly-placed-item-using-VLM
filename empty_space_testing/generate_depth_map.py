import os
import sys
import cv2
import torch
import numpy as np
from PIL import Image

# Add depth_anything_v2 repo to path
repo_path = os.path.join(os.getcwd(), 'depth_anything_v2')
sys.path.append(repo_path)

from depth_anything_v2.dpt import DepthAnythingV2

def generate_depth(image_path, out_dir='depth_results'):
    os.makedirs(out_dir, exist_ok=True)
    
    device = 'cuda' if torch.no_grad() and torch.cuda.is_available() else 'cpu'
    
    model_configs = {
        'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]},
    }
    
    encoder = 'vits'
    model = DepthAnythingV2(**model_configs[encoder])
    checkpoint_path = os.path.join(repo_path, 'checkpoints', f'depth_anything_v2_{encoder}.pth')
    
    if not os.path.exists(checkpoint_path):
        print(f"Error: Checkpoint not found at {checkpoint_path}")
        return

    print(f"Loading model on {device}...")
    model.load_state_dict(torch.load(checkpoint_path, map_location='cpu'))
    model = model.to(device).eval()
    
    print(f"Processing {image_path}...")
    raw_img = cv2.imread(image_path)
    if raw_img is None:
        print(f"Error: Could not read image at {image_path}")
        return
        
    depth = model.infer_image(raw_img) # HxW raw depth map
    
    # Normalize for visualization (0-255)
    depth_norm = (depth - depth.min()) / (depth.max() - depth.min()) * 255.0
    depth_norm = depth_norm.astype(np.uint8)
    
    # Save grayscale
    img_name = os.path.basename(image_path)
    out_name = f"depth_{img_name}"
    cv2.imwrite(os.path.join(out_dir, out_name), depth_norm)
    
    # Save colorized
    depth_color = cv2.applyColorMap(depth_norm, cv2.COLORMAP_MAGMA)
    cv2.imwrite(os.path.join(out_dir, f"color_{out_name}"), depth_color)
    
    print(f"Depth maps saved to {out_dir}")

if __name__ == "__main__":
    if len(sys.argv) > 1:
        img_file = sys.argv[1]
    else:
        img_file = "input/final.png"
    
    generate_depth(img_file)
