import os
import json
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
import torch
import numpy as np
from ultralytics import YOLO
import clip
from sklearn.cluster import DBSCAN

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
        colors = ["red", "green", "blue", "yellow", "purple", "orange", "cyan", "magenta"]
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
    
    # Sort rows by their average Y coordinate (top to bottom)
    sorted_labels = sorted(rows_dict.keys(), key=lambda l: np.mean([(d["bbox"][1] + d["bbox"][3])/2 for d in rows_dict[l]]))
    
    final_rows = []
    for i, label in enumerate(sorted_labels, start=1):
        row = rows_dict[label]
        for det in row:
            det["row_id"] = i
        row.sort(key=lambda d: d["bbox"][0]) # Sort left-to-right
        final_rows.append(row)
    return final_rows

# --------------------------- Audit engine ---------------------------
class PlanogramAuditor:
    def __init__(self, planogram_path: str):
        self.embedder = EmbeddingExtractor()
        with open(planogram_path, "r") as f:
            self.full_planogram = json.load(f)
        
        # Classification Bank (Expected + Potential Distractors)
        self.category_prompts = {
            "milk": ["a white carton of milk", "milk packaging", "rectangular dairy box"],
            "cereal box": ["a box of cereal", "breakfast cereal packaging", "Frosty Flakes cereal box"],
            "orange juice": ["a plastic bottle of orange juice", "orange juice beverage bottle", "yellow cap juice bottle"],
            "canned soup": ["a tin can of soup", "metal canned soup", "red and white soup can"],
            "soda bottle": ["a bottle of pepsi", "dark cola bottle", "dark soda beverage", "plastic pepsi zero bottle"],
            "soda can": ["a small aluminum soda can", "metallic pepsi zero can", "cylindrical drink can", "pepsi soft drink can"],
            "lays milk": ["a rectangular cardboard milk carton", "white and blue milk box with lays logo", "carton of dairy milk", "boxed milk packaging", "square carton with a spout"],
            "lays chips": ["a crumply yellow plastic bag of potato chips", "foil snack bag of lays chips", "puffy yellow bag of chips", "lays potato chips yellow bag"],
            "doritos": ["a bag of doritos", "nacho cheese doritos bag", "triangular corn chips pack"],
            "cheetos": ["a bag of cheetos", "crunchy cheetos snack bag", "orange flaming hot cheetos bag"],
            "pretzels": ["a bag of pretzels", "snyder's pretzel bag", "salted pretzel snack"],
            "popcorn": ["a bag of popcorn", "ready to eat popcorn bag"],
            # Distractors often found in these images
            "shampoo": ["a bottle of shampoo", "hair care product bottle", "toiletries packaging"],
            "trash bags": ["a box of hefty trash bags", "garbage bags storage box", "orange blue trash bag box"],
            "chocolate box": ["a box of snickers", "candy bar display box", "chocolate sweets box"],
            "fabuloso": ["a bottle of fabuloso cleaner", "purple cleaning liquid bottle", "detergent bottle"]
        }
        
        print("Pre-computing category embeddings...")
        self.category_anchors = {}
        for cat, prompts in self.category_prompts.items():
            self.category_anchors[cat] = self.embedder.embed_text_queries(prompts)

    def audit(self, image_path: str, detections_by_row, debug_dir="debug_crops"):
        img_filename = Path(image_path).name
        # Use image-specific planogram or fallback
        image_planogram = self.full_planogram.get(img_filename, {})
        if not image_planogram:
            print(f"Warning: No explicit planogram for {img_filename}. Looking for generic keys.")
            # Fallback to checking if the keys match directly if needed (legacy support)
            image_planogram = self.full_planogram

        os.makedirs(debug_dir, exist_ok=True)
        image = Image.open(image_path).convert("RGB")
        report = {"rows": [], "wrongly_placed_count": 0, "correct_count": 0}
        
        for row_idx, row in enumerate(detections_by_row, start=1):
            row_key = f"row_{row_idx}"
            allowed = image_planogram.get(row_key, [])
            row_results = []
            
            for i, det in enumerate(row):
                bbox = det["bbox"]
                crop = image.crop(bbox)
                emb = self.embedder.embed_image(crop)
                
                # Compare against all known categories
                scores = {cat: float(np.dot(emb, anchor)) for cat, anchor in self.category_anchors.items()}
                top_cat = max(scores, key=scores.get)
                top_score = scores[top_cat]
                
                # Check against planogram
                is_correct = any(allowed_cat in top_cat or top_cat in allowed_cat for allowed_cat in allowed)
                
                status = "correct" if is_correct else "misplaced"
                entry = {
                    "bbox_id": f"R{row_idx}_I{i}",
                    "bbox": bbox,
                    "vlm_seen_as": top_cat,
                    "vlm_confidence": round(top_score, 3),
                    "expected": allowed,
                    "status": status
                }
                
                # Save crop for visual debug
                crop_filename = f"{img_filename}_{entry['bbox_id']}_{status}_{top_cat}.jpg"
                crop.save(os.path.join(debug_dir, crop_filename))
                
                row_results.append(entry)
                if status == "correct": report["correct_count"] += 1
                else: report["wrongly_placed_count"] += 1
                
            report["rows"].append({"row_id": row_idx, "items": row_results})
        return report

def draw_final(image_path: str, report: dict, out_path: str):
    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    try: font = ImageFont.truetype("arial.ttf", 22)
    except: font = ImageFont.load_default()

    for row in report["rows"]:
        for item in row["items"]:
            color = "green" if item["status"] == "correct" else "red"
            draw.rectangle(item["bbox"], outline=color, width=4)
            if item["status"] == "misplaced":
                label = f"VLM: {item['vlm_seen_as']}"
                draw.text((item["bbox"][0], item["bbox"][1]-25), label, fill="red", font=font)
    img.save(out_path)

def run_audit(img_file="input/testing.PNG", audit_dir="audit_results_v2"):
    os.makedirs(audit_dir, exist_ok=True)
    detector = ObjectDetector()
    auditor = PlanogramAuditor("planogram.json")
    debugger = StepDebugger(audit_dir)
    
    img_path = Path(img_file)
    prefix = f"{img_path.stem}_"
    
    print(f"\nStep 1: Detecting products in {img_file}...")
    detections = detector.detect(img_file)
    debugger.save_step1_detections(img_file, detections, prefix=prefix)
    
    print("Step 2: Clustering into rows...")
    rows = cluster_rows(detections)
    debugger.save_step2_clustering(img_file, rows, prefix=prefix)
    
    print("Step 3: VLM Semantic Audit...")
    report = auditor.audit(img_file, rows)
    
    print("Step 4: Generating final report...")
    json_path = os.path.join(audit_dir, f"{img_path.stem}_report_v2.json")
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)
    
    annotated_path = os.path.join(audit_dir, f"{img_path.stem}_annotated_v2.jpg")
    draw_final(img_file, report, annotated_path)
    
    print(f"\n--- Audit Summary ({img_path.name}) ---\nCorrect: {report['correct_count']}\nAnomalies: {report['wrongly_placed_count']}")
    print(f"Results saved to: {audit_dir}")

if __name__ == "__main__":
    # Process testing.PNG
    run_audit("input/testing.PNG")
