import os
import sys
import cv2
import torch
import numpy as np
import json
from PIL import Image, ImageDraw
from pathlib import Path
from ultralytics import YOLO

# Add depth_anything_v2 repo to path
# Based on project structure, it resides in 'wrongly_placed/depth_anything_v2'
root_dir = Path("d:/Nabeel/wrongly_placed_item")
repo_path = root_dir / "wrongly_placed" / "depth_anything_v2"
sys.path.append(str(repo_path))

os.environ["ULTRALYTICS_OFFLINE"] = "True"

from depth_anything_v2.dpt import DepthAnythingV2

class HybridEmptySpaceDetector:
    def __init__(self, model_path, depth_checkpoint):
        print("Loading YOLO model...")
        self.model = YOLO(model_path)
        
        print("Loading Depth Anything V2...")
        model_configs = {'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]}}
        self.depth_model = DepthAnythingV2(**model_configs['vits'])
        self.depth_model.load_state_dict(torch.load(depth_checkpoint, map_location='cpu'))
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.depth_model = self.depth_model.to(self.device).eval()

    def get_depth_map(self, image_cv):
        print("Generating depth map...")
        with torch.no_grad():
            depth = self.depth_model.infer_image(image_cv)
        return depth

    def detect_products(self, image_path):
        print("Detecting products...")
        results = self.model(image_path, verbose=False, conf=0.1)
        detections = []
        for r in results:
            for box in r.boxes:
                b = box.xyxy[0].cpu().numpy()
                detections.append({
                    "bbox": [float(b[0]), float(b[1]), float(b[2]), float(b[3])],
                    "conf": float(box.conf)
                })
        print(f"Found {len(detections)} detection(s).")
        return detections

    def cluster_rows(self, detections, eps=50):
        if not detections: return []
        centers = []
        for d in detections:
            centers.append([0, (d["bbox"][1] + d["bbox"][3]) / 2])
        
        from sklearn.cluster import DBSCAN
        clustering = DBSCAN(eps=eps, min_samples=1).fit(centers)
        
        rows = {}
        for idx, label in enumerate(clustering.labels_):
            if label not in rows: rows[label] = []
            rows[label].append(detections[idx])
            
        sorted_rows = []
        for label in sorted(rows.keys()):
            row = sorted(rows[label], key=lambda x: x["bbox"][0])
            sorted_rows.append(row)
            
        # Sort rows by Y
        sorted_rows.sort(key=lambda r: (r[0]["bbox"][1] + r[0]["bbox"][3]) / 2)
        print(f"Clustered into {len(sorted_rows)} row(s).")
        return sorted_rows

    def analyze(self, image_path, out_dir):
        image_cv = cv2.imread(image_path)
        img_h, img_w = image_cv.shape[:2]
        
        depth_map = self.get_depth_map(image_cv)
        # Normalize depth map for logic (higher = further away)
        # DepthAnything usually has higher values for things further away, 
        # but let's normalize it to be sure.
        depth_map_norm = (depth_map - depth_map.min()) / (depth_map.max() - depth_map.min())
        
        detections = self.detect_products(image_path)
        rows = self.cluster_rows(detections)
        
        empty_spaces = []
        recessed_products = []
        
        pil_img = Image.open(image_path).convert("RGB")
        draw = ImageDraw.Draw(pil_img)
        
        # Visualize depth for debugging
        depth_viz = (depth_map_norm * 255).astype(np.uint8)
        depth_viz_color = cv2.applyColorMap(depth_viz, cv2.COLORMAP_MAGMA)
        cv2.imwrite(os.path.join(out_dir, "debug_depth_map.jpg"), depth_viz_color)

        for row_idx, row in enumerate(rows):
            # 1. Calculate front baseline for this row
            # Use median depth of products in this row as "shelf front"
            row_depths = []
            for det in row:
                x1, y1, x2, y2 = map(int, det["bbox"])
                # Sample center of product
                product_depth = np.median(depth_map_norm[y1:y2, x1:x2])
                row_depths.append(product_depth)
            
            baseline_depth = np.median(row_depths) if row_depths else 0.5
            print(f"Row {row_idx}: Baseline depth = {baseline_depth:.3f}")

            # 2. Find Gaps between products
            for i in range(len(row) - 1):
                x_end_prev = row[i]["bbox"][2]
                x_start_next = row[i+1]["bbox"][0]
                
                gap_w = x_start_next - x_end_prev
                if gap_w > 40: # Significant gap
                    # Check depth in the gap
                    y_mid = int((row[i]["bbox"][1] + row[i]["bbox"][3]) / 2)
                    y1 = int(row[i]["bbox"][1])
                    y2 = int(row[i]["bbox"][3])
                    
                    # Sample a strip in the gap
                    gap_x1 = int(x_end_prev)
                    gap_x2 = int(x_start_next)
                    
                    # Apply guardrail: avoid top of shelf by cropping the scan height
                    scan_y1 = int(y1 + (y2-y1)*0.2)
                    scan_y2 = int(y2 - (y2-y1)*0.1)
                    
                    gap_depth = np.median(depth_map_norm[scan_y1:scan_y2, gap_x1:gap_x2])
                    print(f"  Gap Found: x={gap_x1}-{gap_x2}, Depth={gap_depth:.3f} (Baseline={baseline_depth:.3f})")

                    # If gap is significantly deeper (LOWER value in this model) than product baseline
                    # Closer = ~0.8-0.9, Farther = ~0.5-0.7
                    if gap_depth < (baseline_depth - 0.05):
                        empty_spaces.append({
                            "bbox": [gap_x1, y1, gap_x2, y2],
                            "depth": float(gap_depth),
                            "baseline": float(baseline_depth)
                        })
                        draw.rectangle([gap_x1, y1, gap_x2, y2], outline="yellow", width=5)
                        draw.text((gap_x1, y1-20), f"EMPTY (d:{gap_depth:.2f})", fill="yellow")

            # 3. Check for Recessed Products
            for det in row:
                x1, y1, x2, y2 = map(int, det["bbox"])
                product_depth = np.median(depth_map_norm[y1:y2, x1:x2])
                
                # If product is pushed back compared to row baseline (LOWER value)
                if product_depth < (baseline_depth - 0.08):
                    recessed_products.append({
                        "bbox": det["bbox"],
                        "depth": float(product_depth),
                        "baseline": float(baseline_depth)
                    })
                    draw.rectangle(det["bbox"], outline="purple", width=5)
                    draw.text((x1, y1-20), "RECESSED", fill="purple")

        out_path = os.path.join(out_dir, "empty_space_audit.jpg")
        pil_img.save(out_path)
        print(f"Results saved to {out_path}")
        
        return {
            "empty_spaces": empty_spaces,
            "recessed_products": recessed_products
        }

if __name__ == "__main__":
    yolo_model = "d:/Nabeel/wrongly_placed_item/general_product_detection.pt"
    depth_ckpt = "d:/Nabeel/wrongly_placed_item/wrongly_placed/depth_anything_v2/checkpoints/depth_anything_v2_vits.pth"
    
    detector = HybridEmptySpaceDetector(yolo_model, depth_ckpt)
    
    test_img = "d:/Nabeel/wrongly_placed_item/empty_space_testing/empty_space_testing.png"
    results = detector.analyze(test_img, "d:/Nabeel/wrongly_placed_item/empty_space_testing")
    
    with open("d:/Nabeel/wrongly_placed_item/empty_space_testing/empty_space_results.json", "w") as f:
        json.dump(results, f, indent=4)
