import os
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import torch
import numpy as np
from ultralytics import YOLO
import clip
from sklearn.cluster import DBSCAN
import cv2
os.environ["ULTRALYTICS_OFFLINE"] = "True"

# --------------------------- Detector ---------------------------
class ObjectDetector:
    def __init__(self, model_path: str = "general_product_detection.pt"):
        self.model = YOLO(model_path)
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model.to(self.device)

    def detect(self, image_path: str):
        """Return list of detections: each is dict with bbox and confidence"""
        results = self.model(image_path)
        detections = []
        for r in results:
            boxes = r.boxes
            for b in boxes:
                xyxy = b.xyxy.cpu().numpy().flatten().tolist()  # [x1, y1, x2, y2]
                try:
                    conf = float(b.conf.item())
                except Exception:
                    conf = float(b.conf.cpu().numpy())
                detections.append({"bbox": xyxy, "confidence": conf})
        return detections

# --------------------------- Embedding extractor ---------------------------
class EmbeddingExtractor:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.model, self.preprocess = clip.load("ViT-B/32", device=self.device)
        self.model.eval()

    def embed_image(self, pil_image: Image.Image):
        with torch.no_grad():
            tensor = self.preprocess(pil_image).unsqueeze(0).to(self.device)
            embedding = self.model.encode_image(tensor)
            embedding = embedding / embedding.norm(dim=-1, keepdim=True)
        return embedding.squeeze(0).cpu().numpy()

    def embed_text_queries(self, queries: list):
        """Encode multiple text queries and return the mean embedding"""
        with torch.no_grad():
            text_tokens = clip.tokenize(queries).to(self.device)
            embeddings = self.model.encode_text(text_tokens)
            embeddings = embeddings / embeddings.norm(dim=-1, keepdim=True)
            mean_embedding = embeddings.mean(dim=0)
            mean_embedding = mean_embedding / mean_embedding.norm(dim=-1, keepdim=True)
        return mean_embedding.cpu().numpy()

# --------------------------- Debugger Steps ---------------------------
class StepDebugger:
    def __init__(self, output_dir: str):
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        try:
            self.font = ImageFont.truetype("arial.ttf", 20)
        except:
            self.font = ImageFont.load_default()

    def save_step1_detections(self, image_path: str, detections: list, prefix=""):
        img = Image.open(image_path).convert("RGB")
        draw = ImageDraw.Draw(img)
        for d in detections:
            draw.rectangle(d["bbox"], outline="cyan", width=3)
        img.save(os.path.join(self.output_dir, f"{prefix}step1_detections.jpg"))

    def save_step2_clustering(self, image_path: str, rows: list, prefix=""):
        img = Image.open(image_path).convert("RGB")
        draw = ImageDraw.Draw(img)
        colors = ["cyan", "magenta", "orange", "blue", "green", "red"]
        for i, row in enumerate(rows):
            color = colors[i % len(colors)]
            for d in row:
                draw.rectangle(d["bbox"], outline=color, width=4)
                draw.text((d["bbox"][0], d["bbox"][1]-20), f"Row {i+1}", fill=color, font=self.font)
        img.save(os.path.join(self.output_dir, f"{prefix}step2_clustering.jpg"))

# --------------------------- Row clustering ---------------------------
def cluster_rows(detections, eps: float = 40.0, min_samples: int = 1):
    if not detections:
        return []
    centers_y = np.array([(d["bbox"][1] + d["bbox"][3]) / 2.0 for d in detections]).reshape(-1, 1)
    clustering = DBSCAN(eps=eps, min_samples=min_samples).fit(centers_y)
    labels = clustering.labels_
    
    rows_dict = {}
    for det, label in zip(detections, labels):
        rows_dict.setdefault(label, []).append(det)
    
    sorted_labels = sorted(rows_dict.keys(), key=lambda l: np.mean([(d["bbox"][1] + d["bbox"][3])/2 for d in rows_dict[l]]))
    
    final_rows = []
    for i, label in enumerate(sorted_labels, start=1):
        row = rows_dict[label]
        row.sort(key=lambda d: d["bbox"][0]) 
        final_rows.append(row)
    return final_rows
# --------------------------- Local Condition Checker ---------------------------
class ConditionChecker:
    def __init__(self, clip_embedder: EmbeddingExtractor):
        self.embedder = clip_embedder
        # Load a generic OBB model for orientation
        print("Loading YOLOv8n-OBB model...")
        model_path = os.path.join(os.getcwd(), "yolov8n-obb.pt")
        self.obb_model = YOLO(model_path, task='obb')
        print("OBB model loaded.")
        
        # Condition Prompts for Zero-Shot Classification
        self.condition_queries = {
            "upside down": ["upside down label", "inverted product packaging", "bottom of product facing up"],
            "damaged": ["a crushed package", "dented box", "crumpled snack bag", "damaged packaging"],
            "normal": ["an upright product", "straight standing product", "correctly oriented product", "perfectly aligned upright item"]
        }
        
        print("Pre-computing condition embeddings...")
        self.condition_anchors = {}
        for cond, prompts in self.condition_queries.items():
            self.condition_anchors[cond] = self.embedder.embed_text_queries(prompts)

    def check_condition(self, pil_image: Image.Image, bbox: list):
        """
        Detects product status using Aspect Ratio, YOLO OBB (Orientation), and CLIP (Semantic).
        """
        w = bbox[2] - bbox[0]
        h = bbox[3] - bbox[1]

        # 1. Height / Width Aspect Ratio for FALLEN
        if h / max(w, 1) < 0.6:
            return "fallen", "HIGH"

        # 2. YOLO OBB for Rotation/Tilted (Temporarily disabled due to load issues)
        # if hasattr(self, 'obb_model'):
        #     results = self.obb_model(pil_image, verbose=False)
        #     if len(results) > 0 and results[0].obb is not None:
        #         for obb in results[0].obb:
        #             angle_rad = float(obb.angle.cpu().numpy())
        #             angle_deg = np.degrees(angle_rad)
        #             if abs(angle_deg) > 15 and abs(angle_deg - 90) > 15:
        #                 return "tilted", "HIGH"

        # 3. Local CLIP (fallback for damaged / upside down)
        crop_emb = self.embedder.embed_image(pil_image)
        scores = {cond: float(np.dot(crop_emb, anchor)) for cond, anchor in self.condition_anchors.items()}
        
        normal_score = scores.get("normal", 0)
        top_cond = max(scores, key=scores.get)
        top_score = scores[top_cond]
        
        ANOMALY_THRESHOLD = 0.25 
        MARGIN = 0.04
        
        if top_cond == "normal":
            return "normal", "HIGH"
        
        if top_cond in ["upside down", "damaged"] and top_score > (normal_score + MARGIN) and top_score > ANOMALY_THRESHOLD:
            return top_cond, "MEDIUM"
        
        return "normal", "LOW"

# --------------------------- Audit engine ---------------------------
class PlanogramAuditor:
    def __init__(self, planogram_path: str):
        self.embedder = EmbeddingExtractor()
        self.condition_checker = ConditionChecker(self.embedder)
        with open(planogram_path, "r") as f:
            self.full_planogram = json.load(f)
        
        self.category_prompts = {
            "milk bottles": ["a white plastic bottle of milk", "milk jug", "dairy bottle"],
            "cereal": ["a cardboard cereal box", "breakfast cereal packaging", "rectangular cereal brand box"],
            "lays chips": ["a yellow or green bag of potato chips", "lays potato chips bag", "classic potato chips"],
            "pepsi bottle": ["a blue plastic bottle of pepsi cola", "pepsi bottle", "blue label soda"],
            "ramen noodles": ["a rectangular pack of instant ramen noodles", "cup noodles", "dried noodle block"],
            "soda bottle": ["plastic soda bottle with cap", "carbonated drink bottle", "clear beverage bottle"],
            "soda can": ["aluminum soda can", "tin of soda", "coke can", "pepsi can"],
            "cereal box": ["cereal packaging box", "tall cardboard food box"],
            "doritos": ["a purple or red bag of doritos", "triangular tortilla chips", "nacho cheese chips"],
            "cheetos": ["a bright orange bag of cheetos", "cheesy crunchy snacks", "orange puffed snacks"],
            "pretzels": ["a bag of hard pretzels", "brown twisted salty snacks", "pretzels packaging"],
            "popcorn": ["a bag of white popcorn", "popped corn snacks", "popcorn kernel bag"],
            "lays milk": ["a white bag of lays chips", "milk flavored potato chips", "white lays packaging"]
        }
        
        print("Pre-computing category embeddings...")
        self.category_anchors = {}
        for cat, prompts in self.category_prompts.items():
            self.category_anchors[cat] = self.embedder.embed_text_queries(prompts)

    def audit(self, image_path: str, detections_by_row, debug_dir="debug_crops"):
        img_filename = Path(image_path).name
        # Case-insensitive lookup for planogram
        image_planogram = {}
        for k, v in self.full_planogram.items():
            if k.lower() == img_filename.lower():
                image_planogram = v
                print(f"DEBUG: Found planogram for {img_filename} (Key: {k})")
                break
        
        if not image_planogram:
            print(f"DEBUG: WARNING: No planogram found for {img_filename}! Audit will flag everything as Incorrect.")
        os.makedirs(debug_dir, exist_ok=True)
        image = Image.open(image_path).convert("RGB")
        img_w, _ = image.size
        
        report = {
            "wrong_placed": [],
            "incorrect": [],
            "empty_spaces": [],
            "summary": {
                "total_products_analyzed": 0,
                "wrong_placed_count": 0,
                "incorrect_count": 0,
                "empty_space_count": 0
            }
        }
        
        all_detections = [item for row in detections_by_row for item in row]
        report["summary"]["total_products_analyzed"] = len(all_detections)
        
        # We also want to keep a local mapping of ID to bbox for drawing
        id_to_bbox = {}

        for row_idx, row in enumerate(detections_by_row, start=1):
            row_key = f"row_{row_idx}"
            allowed = image_planogram.get(row_key, [])
            
            for i, det in enumerate(row):
                bbox = det["bbox"]
                bbox_id = f"R{row_idx}_I{i}"
                id_to_bbox[bbox_id] = bbox
                crop = image.crop(bbox)
                
                # Pass 1: Classification
                emb = self.embedder.embed_image(crop)
                scores = {cat: float(np.dot(emb, anchor)) for cat, anchor in self.category_anchors.items()}
                top_cat = max(scores, key=scores.get)
                
                # Improved matching: Word-based overlap and semantic clusters
                top_cat_simple = top_cat.lower().replace("_", " ")
                top_words = set(top_cat_simple.split())
                
                is_incorrect = True
                match_reason = "No match"
                for allowed_cat in allowed:
                    allowed_simple = allowed_cat.lower().replace("_", " ")
                    allowed_words = set(allowed_simple.split())
                    
                    # 1. Direct string match or inclusion
                    if allowed_simple in top_cat_simple or top_cat_simple in allowed_simple:
                        is_incorrect = False; match_reason = "String Inclusion"; break
                    
                    # 2. Word overlap (at least one significant word)
                    # Broaden excluded words to focus on brands
                    excluded = {"a", "the", "of", "and", "bottle", "can", "chips", "box", "bag", "pack", "bottles", "cans", "packaging", "packet"}
                    significant_words = allowed_words - excluded
                    if not significant_words: significant_words = allowed_words # fallback
                    
                    if any(w in top_words for w in significant_words):
                        is_incorrect = False; match_reason = "Word Overlap"; break
                        
                    # 3. Special semantic mapping
                    if "pepsi" in top_cat_simple and "soda" in allowed_simple:
                        is_incorrect = False; match_reason = "Pepsi/Soda Mapping"; break
                    if "noodle" in top_cat_simple and "ramen" in allowed_simple:
                        is_incorrect = False; match_reason = "Noodle/Ramen Mapping"; break
                    if "chip" in top_cat_simple and any(snack in allowed_simple for snack in ["doritos", "cheetos", "pretzels", "popcorn", "lays"]):
                        is_incorrect = False; match_reason = "Snack/Chip Mapping"; break

                # Log every match decision for debugging
                with open("audit_match_debug.log", "a") as logf:
                    logf.write(f"IMG={img_filename} ROW={row_key} TOP={top_cat} ALLOWED={allowed} STATUS={'OK' if not is_incorrect else 'FAIL'} REASON={match_reason}\n")
                
                if is_incorrect:
                    print(f"DEBUG Match Fail: Top={top_cat_simple}, Allowed={allowed}")
                else:
                    print(f"DEBUG Match Success: Top={top_cat_simple}, Allowed={allowed}")
                
                # Pass 2: Condition (Local CLIP + Geometry)
                status, confidence = self.condition_checker.check_condition(crop, bbox)
                
                if is_incorrect:
                    report["incorrect"].append({
                        "bbox_id": bbox_id,
                        "bbox": bbox, # Include for easier drawing
                        "reason": f"Expected {allowed}, found {top_cat}",
                        "confidence": "HIGH"
                    })
                    report["summary"]["incorrect_count"] += 1
                
                if status != "normal":
                    report["wrong_placed"].append({
                        "bbox_id": bbox_id,
                        "bbox": bbox, # Include for easier drawing
                        "reason": status,
                        "confidence": confidence
                    })
                    report["summary"]["wrong_placed_count"] += 1
                
                # Save crop for debugging
                crop_filename = f"{img_filename}_{bbox_id}_{top_cat}_{status}.jpg"
                crop.save(os.path.join(debug_dir, crop_filename))
            
            # --- Gap Detection ---
            if len(row) > 0:
                widths = [d["bbox"][2] - d["bbox"][0] for d in row]
                med_width = np.median(widths)
                threshold = med_width * 0.3
                
                def add_gap_slots(x0, x1, y1, y2):
                    dist = x1 - x0
                    if dist <= threshold or dist < 25: return
                    num = max(1, int(round(dist / med_width)))
                    sw = dist / num
                    for s in range(num):
                        s_x0, s_x1 = x0 + (s * sw) + 3, x0 + ((s + 1) * sw) - 3
                        if s_x1 <= s_x0: continue
                        gap_bbox = [s_x0, y1, s_x1, y2]
                        
                        is_occupied = False
                        for d in all_detections:
                            db = d["bbox"]
                            ix0, iy0, ix1, iy1 = max(s_x0, db[0]), max(y1, db[1]), min(s_x1, db[2]), min(y2, db[3])
                            if ix1 > ix0 and iy1 > iy0:
                                inter = (ix1 - ix0) * (iy1 - iy0)
                                if inter / ((s_x1 - s_x0) * (y2 - y1)) > 0.2:
                                    is_occupied = True; break
                        if not is_occupied:
                            report["empty_spaces"].append({
                                "bbox": gap_bbox,
                                "reason": "gap detected between products",
                                "confidence": "HIGH"
                            })
                            report["summary"]["empty_space_count"] += 1

                add_gap_slots(0, row[0]["bbox"][0], row[0]["bbox"][1], row[0]["bbox"][3])
                for j in range(len(row)-1):
                    y1_g = min(row[j]["bbox"][1], row[j+1]["bbox"][1])
                    y2_g = max(row[j]["bbox"][3], row[j+1]["bbox"][3])
                    add_gap_slots(row[j]["bbox"][2], row[j+1]["bbox"][0], y1_g, y2_g)
                add_gap_slots(row[-1]["bbox"][2], img_w, row[-1]["bbox"][1], row[-1]["bbox"][3])
                
        return report

def draw_final(image_path: str, report: dict, out_path: str):
    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)

    # Draw Empty Spaces (Yellow)
    for gap in report["empty_spaces"]:
        draw.rectangle(gap["bbox"], outline="yellow", width=6)
    
    # Draw Incorrect Items (Red)
    for item in report["incorrect"]:
        draw.rectangle(item["bbox"], outline="red", width=8)
            
    # Draw Wrongly Placed (Orange)
    for item in report["wrong_placed"]:
        draw.rectangle(item["bbox"], outline="orange", width=6)

    img.save(out_path)

def run_audit(img_file="input/final.png", audit_dir="audit_results_v3"):
    os.makedirs(audit_dir, exist_ok=True)
    detector = ObjectDetector()
    auditor = PlanogramAuditor("planogram.json")
    debugger = StepDebugger(audit_dir)
    img_path = Path(img_file)
    prefix = f"{img_path.stem}_"
    
    detections = detector.detect(img_file)
    debugger.save_step1_detections(img_file, detections, prefix=prefix)
    rows = cluster_rows(detections)
    debugger.save_step2_clustering(img_file, rows, prefix=prefix)
    
    # Run the audit
    report = auditor.audit(img_file, rows)
    
    json_path = os.path.join(audit_dir, f"{img_path.stem}_report_v3.json")
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)
    
    annotated_path = os.path.join(audit_dir, f"{img_path.stem}_annotated_v3.jpg")
    draw_final(img_file, report, annotated_path)
    print(f"Audit Complete [{img_path.name}]: Wrong Placed={report['summary']['wrong_placed_count']}, Incorrect={report['summary']['incorrect_count']}, Empty={report['summary']['empty_space_count']}")

if __name__ == "__main__":
    # Test on both final and final2
    run_audit("input/final.png")
    run_audit("input/final2.png")
