import os
import sys
import json
import cv2
import torch
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from pathlib import Path

# Add depth_anything_v2 repo to path
repo_path = os.path.join(os.getcwd(), 'depth_anything_v2')
sys.path.append(repo_path)

from depth_anything_v2.dpt import DepthAnythingV2
from run_audit import ObjectDetector, EmbeddingExtractor, ConditionChecker, PlanogramAuditor, cluster_rows

class HybridAuditor(PlanogramAuditor):
    def __init__(self, planogram_path, depth_model_vits):
        super().__init__(planogram_path)
        self.depth_model = depth_model_vits

    def audit_with_depth(self, image_path, detections_by_row, debug_dir="hybrid_audit_results"):
        img_filename = Path(image_path).name
        image_planogram = self.full_planogram.get(img_filename, self.full_planogram)
        os.makedirs(debug_dir, exist_ok=True)
        
        image_cv = cv2.imread(image_path)
        img_h, img_w, _ = image_cv.shape
        
        print("Generating depth map for hybrid audit...")
        depth_map = self.depth_model.infer_image(image_cv)
        # Normalize depth map for easier thresholding (0 = near, 1 = far is usual but DA-V2 might be different)
        # Typically DA-V2 output: larger values are closer. Let's check.
        # Verified: DA-V2 returns relative depth where LARGER values = CLOSER.
        # So we want to find SMALLER values for empty spaces.
        depth_min, depth_max = depth_map.min(), depth_map.max()
        depth_norm = (depth_map - depth_min) / (depth_max - depth_min) # 0 to 1, 1 is closest

        report = {
            "wrong_placed": [],
            "incorrect": [],
            "empty_spaces": [],
            "recessed_empty": [], # New category for products pushed back
            "summary": {
                "total_products_analyzed": 0,
                "wrong_placed_count": 0,
                "incorrect_count": 0,
                "empty_space_count": 0,
                "recessed_count": 0
            }
        }
        
        all_detections = [item for row in detections_by_row for item in row]
        report["summary"]["total_products_analyzed"] = len(all_detections)
        
        image_pil = Image.open(image_path).convert("RGB")

        for row_idx, row in enumerate(detections_by_row, start=1):
            row_key = f"row_{row_idx}"
            allowed = image_planogram.get(row_key, [])
            
            # Calculate "Front Row Baseline" for this row
            # We take the 75th percentile of depth in all detections in this row as "Front"
            row_depths = []
            for det in row:
                b = det["bbox"]
                # Take a central crop to avoid background leakage
                y_center = int((b[1] + b[3]) / 2)
                x_center = int((b[0] + b[2]) / 2)
                h_edge = int((b[3] - b[1]) * 0.2)
                w_edge = int((b[2] - b[0]) * 0.2)
                
                # Sample a small area in the middle
                sample = depth_norm[int(b[1]+h_edge):int(b[3]-h_edge), int(b[0]+w_edge):int(b[2]-w_edge)]
                if sample.size > 0:
                    row_depths.append(np.median(sample))
            
            front_baseline = np.percentile(row_depths, 80) if row_depths else 0.8 # Default to "close"

            for i, det in enumerate(row):
                bbox = det["bbox"]
                bbox_id = f"R{row_idx}_I{i}"
                crop = image_pil.crop(bbox)
                
                # Check if recessed
                y_center = int((bbox[1] + bbox[3]) / 2)
                x_center = int((bbox[0] + bbox[2]) / 2)
                h_edge = int((bbox[3] - bbox[1]) * 0.2)
                w_edge = int((bbox[2] - bbox[0]) * 0.2)
                sample = depth_norm[int(bbox[1]+h_edge):int(bbox[3]-h_edge), int(bbox[0]+w_edge):int(bbox[2]-w_edge)]
                
                is_recessed = False
                if sample.size > 0:
                    med_depth = np.median(sample)
                    # If depth is significantly smaller than baseline (smaller = further away)
                    if med_depth < (front_baseline - 0.15):
                        is_recessed = True

                # Identification & Condition
                emb = self.embedder.embed_image(crop)
                scores = {cat: float(np.dot(emb, anchor)) for cat, anchor in self.category_anchors.items()}
                top_cat = max(scores, key=scores.get)
                
                is_incorrect = not any(allowed_cat in top_cat or top_cat in allowed_cat for allowed_cat in allowed)
                status, confidence = self.condition_checker.check_condition(crop, bbox)
                
                if is_incorrect:
                    report["incorrect"].append({"bbox_id": bbox_id, "bbox": bbox, "reason": f"Expected {allowed}, found {top_cat}"})
                    report["summary"]["incorrect_count"] += 1
                
                if is_recessed:
                    report["recessed_empty"].append({"bbox_id": bbox_id, "bbox": bbox, "reason": "product pushed back / front empty"})
                    report["summary"]["recessed_count"] += 1
                elif status != "normal":
                    report["wrong_placed"].append({"bbox_id": bbox_id, "bbox": bbox, "reason": status, "confidence": confidence})
                    report["summary"]["wrong_placed_count"] += 1

            # --- Combined Gap Detection ---
            # Existing 2D logic
            if len(row) > 0:
                widths = [d["bbox"][2] - d["bbox"][0] for d in row]
                med_width = np.median(widths)
                threshold = med_width * 0.3
                
                def add_hybrid_gap(x0, x1, y1, y2):
                    dist = x1 - x0
                    if dist <= threshold or dist < 25: return
                    num = max(1, int(round(dist / med_width)))
                    sw = dist / num
                    for s in range(num):
                        s_x0, s_x1 = x0 + (s * sw) + 3, x0 + ((s + 1) * sw) - 3
                        # Depth Guardrail: Check depth in this "gap"
                        # Only flag as empty if the depth is "deep" (small value)
                        # We ignore the top 15% of the shelf height to skip the shelf-top gap
                        shelf_h = y2 - y1
                        check_y1 = int(y1 + shelf_h * 0.2)
                        check_y2 = int(y2 - shelf_h * 0.1)
                        check_x1 = int(s_x0 + (s_x1 - s_x0) * 0.2)
                        check_x2 = int(s_x1 - (s_x1 - s_x0) * 0.2)
                        
                        depth_crop = depth_norm[check_y1:check_y2, check_x1:check_x2]
                        if depth_crop.size > 0:
                            avg_depth = np.mean(depth_crop)
                            # If avg depth is deep (small) -> confirm empty
                            if avg_depth < (front_baseline - 0.1):
                                report["empty_spaces"].append({
                                    "bbox": [s_x0, y1, s_x1, y2],
                                    "reason": "depth-confirmed empty space",
                                    "confidence": "HIGH"
                                })
                                report["summary"]["empty_space_count"] += 1

                add_hybrid_gap(0, row[0]["bbox"][0], row[0]["bbox"][1], row[0]["bbox"][3])
                for j in range(len(row)-1):
                    y1_g = min(row[j]["bbox"][1], row[j+1]["bbox"][1])
                    y2_g = max(row[j]["bbox"][3], row[j+1]["bbox"][3])
                    add_hybrid_gap(row[j]["bbox"][2], row[j+1]["bbox"][0], y1_g, y2_g)
                add_hybrid_gap(row[-1]["bbox"][2], img_w, row[-1]["bbox"][1], row[-1]["bbox"][3])
                
        return report, depth_norm

def draw_hybrid(image_path, report, depth_norm, out_path):
    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    
    # Yellow: 2D gaps confirmed by depth
    for gap in report["empty_spaces"]:
        draw.rectangle(gap["bbox"], outline="yellow", width=6)
    
    # Purple: Recessed products (detected but deep)
    for item in report["recessed_empty"]:
        draw.rectangle(item["bbox"], outline="purple", width=8)
        
    # Red: Incorrect
    for item in report["incorrect"]:
        draw.rectangle(item["bbox"], outline="red", width=4)
        
    # Orange: Wrong placed (Disabled per user request)
    # for item in report["wrong_placed"]:
    #     draw.rectangle(item["bbox"], outline="orange", width=4)

    img.save(out_path)
    
    # Save depth overlay for verification
    depth_vis = (depth_norm * 255).astype(np.uint8)
    depth_vis = cv2.applyColorMap(depth_vis, cv2.COLORMAP_MAGMA)
    depth_pil = Image.fromarray(cv2.cvtColor(depth_vis, cv2.COLOR_BGR2RGB))
    depth_pil.save(out_path.replace(".jpg", "_depth_verify.jpg"))

def run_hybrid_audit(img_file):
    out_dir = "hybrid_audit_results"
    os.makedirs(out_dir, exist_ok=True)
    os.environ["ULTRALYTICS_OFFLINE"] = "True"
    
    # Load Depth Model
    model_configs = {'vits': {'encoder': 'vits', 'features': 64, 'out_channels': [48, 96, 192, 384]}}
    depth_model = DepthAnythingV2(**model_configs['vits'])
    checkpoint = os.path.join('depth_anything_v2', 'checkpoints', 'depth_anything_v2_vits.pth')
    depth_model.load_state_dict(torch.load(checkpoint, map_location='cpu'))
    depth_model = depth_model.to('cuda' if torch.cuda.is_available() else 'cpu').eval()
    
    detector = ObjectDetector()
    auditor = HybridAuditor("planogram.json", depth_model)
    
    detections = detector.detect(img_file)
    rows = cluster_rows(detections)
    
    report, depth_norm = auditor.audit_with_depth(img_file, rows, out_dir)
    
    img_name = Path(img_file).stem
    json_path = os.path.join(out_dir, f"{img_name}_hybrid_report.json")
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)
        
    annotated_path = os.path.join(out_dir, f"{img_name}_hybrid_annotated.jpg")
    draw_hybrid(img_file, report, depth_norm, annotated_path)
    
    print(f"Hybrid Audit Complete: Empty={report['summary']['empty_space_count']}, Recessed={report['summary']['recessed_count']}")

if __name__ == "__main__":
    run_hybrid_audit("input/final.png")
    run_hybrid_audit("input/final2.png")
    run_hybrid_audit("input/1.JPG")
