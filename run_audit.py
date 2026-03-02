import os
import json
from pathlib import Path
from PIL import Image, ImageDraw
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
                # b.conf may be a tensor of shape (1,) – extract a scalar safely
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

    def embed(self, pil_image: Image.Image):
        with torch.no_grad():
            tensor = self.preprocess(pil_image).unsqueeze(0).to(self.device)
            embedding = self.model.encode_image(tensor)
            embedding = embedding / embedding.norm(dim=-1, keepdim=True)
        return embedding.squeeze(0).cpu().numpy()

# --------------------------- Row clustering ---------------------------
def cluster_rows(detections, eps: float = 30.0, min_samples: int = 1):
    """Cluster detections into rows using DBSCAN on the y‑center of each bbox.
    Returns a list of rows, each row is a list of detection dicts with an added
    ``row_id`` field (starting from 1)."""
    if not detections:
        return []
    centers_y = []
    for det in detections:
        x1, y1, x2, y2 = det["bbox"]
        centers_y.append((y1 + y2) / 2.0)
    centers_y = np.array(centers_y).reshape(-1, 1)
    clustering = DBSCAN(eps=eps, min_samples=min_samples).fit(centers_y)
    labels = clustering.labels_
    rows = {}
    for det, label in zip(detections, labels):
        row_id = int(label) + 1  # DBSCAN labels start at 0, -1 is noise (treated as its own row)
        det["row_id"] = row_id
        rows.setdefault(row_id, []).append(det)
    # Sort rows by row_id
    return [rows[key] for key in sorted(rows.keys())]

# --------------------------- Audit engine ---------------------------
class RowConsensusAuditor:
    def __init__(self, similarity_threshold: float = 0.75):
        self.similarity_threshold = similarity_threshold
        self.embedder = EmbeddingExtractor()

    def _crop(self, image: Image.Image, bbox):
        x1, y1, x2, y2 = map(int, bbox)
        return image.crop((x1, y1, x2, y2))

    def audit(self, image_path: str, detections_by_row):
        image = Image.open(image_path).convert("RGB")
        report = {
            "rows_detected": len(detections_by_row),
            "wrongly_placed": [],
            "correct": [],
            "summary": {}
        }
        for row_idx, row in enumerate(detections_by_row, start=1):
            embeddings = []
            for det in row:
                crop = self._crop(image, det["bbox"])
                emb = self.embedder.embed(crop)
                embeddings.append(emb)
                det["embedding"] = emb
            # row centroid (mean embedding)
            row_centroid = np.mean(embeddings, axis=0)
            row_centroid = row_centroid / np.linalg.norm(row_centroid)
            for i, det in enumerate(row):
                sim = np.dot(det["embedding"], row_centroid)
                bbox_id = f"BBOX_R{row_idx}_{i}"
                if sim < self.similarity_threshold:
                    report["wrongly_placed"].append({
                        "bbox_id": bbox_id,
                        "bbox": det["bbox"],
                        "similarity": round(float(sim), 3),
                        "reason": "Low similarity to row centroid"
                    })
                else:
                    report["correct"].append({
                        "bbox_id": bbox_id,
                        "bbox": det["bbox"],
                        "similarity": round(float(sim), 3)
                    })
        report["summary"] = {
            "rows_detected": report["rows_detected"],
            "wrongly_placed_count": len(report["wrongly_placed"]),
            "correct_count": len(report["correct"])
        }
        return report

# --------------------------- Helper to draw results ---------------------------
def draw_report(image_path: str, report: dict, out_path: str):
    img = Image.open(image_path).convert("RGB")
    draw = ImageDraw.Draw(img)
    # red for anomalies, green for correct
    for item in report.get("wrongly_placed", []):
        x1, y1, x2, y2 = item["bbox"]
        draw.rectangle([x1, y1, x2, y2], outline="red", width=3)
    for item in report.get("correct", []):
        x1, y1, x2, y2 = item["bbox"]
        draw.rectangle([x1, y1, x2, y2], outline="green", width=2)
    img.save(out_path)

# --------------------------- Main script ---------------------------
def run_audit_on_folder(input_folder: str = "input", output_folder: str = "audit_results"):
    os.makedirs(output_folder, exist_ok=True)
    detector = ObjectDetector()
    auditor = RowConsensusAuditor()
    image_paths = [p for p in Path(input_folder).glob("*.png")]
    for img_path in image_paths:
        print(f"\nProcessing {img_path.name} ...")
        detections = detector.detect(str(img_path))
        rows = cluster_rows(detections)
        report = auditor.audit(str(img_path), rows)
        # Save JSON report
        json_path = Path(output_folder) / f"{img_path.stem}_report.json"
        with open(json_path, "w") as f:
            json.dump(report, f, indent=2)
        # Save annotated image
        annotated_path = Path(output_folder) / f"{img_path.stem}_annotated.jpg"
        draw_report(str(img_path), report, str(annotated_path))
        print(f"Report saved to {json_path}")
        print(f"Annotated image saved to {annotated_path}")

if __name__ == "__main__":
    run_audit_on_folder()
