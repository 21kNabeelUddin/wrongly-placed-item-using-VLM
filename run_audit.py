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
        colors = ["cyan", "magenta", "orange", "blue", "green", "red"]
        for i, row in enumerate(rows):
            color = colors[i % len(colors)]
            for d in row:
                draw.rectangle(d["bbox"], outline=color, width=4)
                draw.text((d["bbox"][0], d["bbox"][1]-20), f"Row {i+1}", fill=color, font=self.font)
        img.save(os.path.join(self.output_dir, f"{prefix}step2_clustering.jpg"))

# --------------------------- Row clustering ---------------------------
def cluster_rows(detections, eps: float = 100.0, min_samples: int = 1):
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
        
        # Classification Bank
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
        image_planogram = self.full_planogram.get(img_filename, {})
        if not image_planogram:
            image_planogram = self.full_planogram

        os.makedirs(debug_dir, exist_ok=True)
        image = Image.open(image_path).convert("RGB")
        img_w, _ = image.size
        report = {"rows": [], "wrongly_placed_count": 0, "correct_count": 0}
        # Flatten for global collision check
        all_detections = [item for row in detections_by_row for item in row]
        
        for row_idx, row in enumerate(detections_by_row, start=1):
            row_key = f"row_{row_idx}"
            allowed = image_planogram.get(row_key, [])
            row_results = []
            
            for i, det in enumerate(row):
                bbox = det["bbox"]
                crop = image.crop(bbox)
                emb = self.embedder.embed_image(crop)
                scores = {cat: float(np.dot(emb, anchor)) for cat, anchor in self.category_anchors.items()}
                top_cat = max(scores, key=scores.get)
                top_score = scores[top_cat]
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
                crop_filename = f"{img_filename}_{entry['bbox_id']}_{status}_{top_cat}.jpg"
                crop.save(os.path.join(debug_dir, crop_filename))
                row_results.append(entry)
                if status == "correct": report["correct_count"] += 1
                else: report["wrongly_placed_count"] += 1
            
            # --- Better Gap Detection (Slot Splitting) ---
            empty_spaces = []
            if len(row) > 0:
                widths = [d["bbox"][2] - d["bbox"][0] for d in row]
                med_width = np.median(widths)
                # Lower threshold for internal gaps to 30% of product width
                threshold = med_width * 0.3 
                
                img_w, _ = image.size
                
                def add_gap_slots(x0, x1, y1, y2, gtype):
                    dist = x1 - x0
                    if dist <= threshold: return
                    if dist < 25: return # Skip very tiny gaps (noise)
                    
                    num = max(1, int(round(dist / med_width)))
                    sw = dist / num
                    for s in range(num):
                        s_x0 = x0 + (s * sw) + 3
                        s_x1 = x0 + ((s + 1) * sw) - 3
                        if s_x1 > s_x0:
                            # Use a slightly larger Y range for the gap box to ensure it stands out
                            # and encompasses the shelf area
                            gap_bbox = [s_x0, y1, s_x1, y2]
                            
                            is_occupied = False
                            for det in all_detections: 
                                dbox = det["bbox"]
                                ix0 = max(s_x0, dbox[0])
                                iy0 = max(y1, dbox[1])
                                ix1 = min(s_x1, dbox[2])
                                iy1 = min(y2, dbox[3])
                                
                                if ix1 > ix0 and iy1 > iy0:
                                    inter_area = (ix1 - ix0) * (iy1 - iy0)
                                    # Use a smaller threshold (20%) to be more lenient 
                                    # and catch gaps that might slightly overlap with items
                                    if inter_area / ((s_x1 - s_x0) * (y2 - y1)) > 0.2:
                                        is_occupied = True
                                        break
                            
                            if not is_occupied:
                                empty_spaces.append({
                                    "bbox": gap_bbox,
                                    "gap_width": round(sw, 2),
                                    "type": f"{gtype}_{s}"
                                })

                # 1. Check Left Edge
                add_gap_slots(0, row[0]["bbox"][0], row[0]["bbox"][1], row[0]["bbox"][3], "edge_left")
                
                # 2. Check Between Items
                sorted_row = sorted(row, key=lambda x: x["bbox"][0])
                current_max_x = sorted_row[0]["bbox"][2]
                for i in range(1, len(sorted_row)):
                    next_min_x = sorted_row[i]["bbox"][0]
                    if next_min_x > current_max_x + threshold:
                        # Use the combined Y-range of the adjacent items for the gap
                        y1_gap = min(sorted_row[i-1]["bbox"][1], sorted_row[i]["bbox"][1])
                        y2_gap = max(sorted_row[i-1]["bbox"][3], sorted_row[i]["bbox"][3])
                        add_gap_slots(current_max_x, next_min_x, y1_gap, y2_gap, "internal")
                    current_max_x = max(current_max_x, sorted_row[i]["bbox"][2])
                
                # 3. Check Right Edge
                add_gap_slots(current_max_x, img_w, sorted_row[-1]["bbox"][1], sorted_row[-1]["bbox"][3], "edge_right")
            
            report["rows"].append({
                "row_id": row_idx, 
                "items": row_results, 
                "empty_spaces": empty_spaces
            })
        return report

def draw_final(image_path: str, report: dict, out_path: str):
    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    try: font = ImageFont.truetype("arial.ttf", 22)
    except: font = ImageFont.load_default()

    for row in report["rows"]:
        for item in row["items"]:
            # Increased visibility for misplaced items
            color = "green" if item["status"] == "correct" else "red"
            thickness = 6 if item["status"] == "misplaced" else 4
            draw.rectangle(item["bbox"], outline=color, width=thickness)
            if item["status"] == "misplaced":
                label = f"VLM: {item['vlm_seen_as']}"
                draw.text((item["bbox"][0], item["bbox"][1]-25), label, fill="red", font=font)
        
        for gap in row.get("empty_spaces", []):
            bbox = gap["bbox"]
            draw.rectangle(bbox, outline="yellow", width=4)
            draw.text((bbox[0], bbox[1] + 5), "EMPTY", fill="yellow", font=font)
    img.save(out_path)

def run_audit(img_file="input/empty_space.png", audit_dir="audit_results_v2"):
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
    report = auditor.audit(img_file, rows)
    
    json_path = os.path.join(audit_dir, f"{img_path.stem}_report_v2.json")
    with open(json_path, "w") as f:
        json.dump(report, f, indent=2)
    
    annotated_path = os.path.join(audit_dir, f"{img_path.stem}_annotated_v2.jpg")
    draw_final(img_file, report, annotated_path)
    print(f"Audit Complete: Correct={report['correct_count']}, Anomalies={report['wrongly_placed_count']}")

if __name__ == "__main__":
    run_audit("input/empty_space.png")
