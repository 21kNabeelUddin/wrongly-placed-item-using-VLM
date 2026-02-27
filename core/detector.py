import torch
from PIL import Image
from ultralytics import YOLOWorld, YOLO
import numpy as np

class GroundedDetector:
    """
    Hybrid detector: 
    - Custom Model for isolating individual products (Localizer).
    - YOLOv11-World for open-vocabulary brand identification (Classifier).
    """
    
    def __init__(self, model_path="general_product_detection.pt", world_model_id="yolov8s-world.pt"):
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        print(f"Loading Localizer from {model_path} and YOLO-World from {world_model_id} on {self.device}...")
        
        # 1. Load the custom product detector (The "Boxer")
        self.product_detector = YOLO(model_path).to(self.device)
        
        # 2. Load YOLO-World (The "Identifier")
        self.world_model = YOLOWorld(world_model_id).to(self.device)

    def calculate_containment(self, small_box, big_box):
        """Calculates how much of small_box is inside big_box."""
        x1 = max(small_box[0], big_box[0])
        y1 = max(small_box[1], big_box[1])
        x2 = min(small_box[2], big_box[2])
        y2 = min(small_box[3], big_box[3])
        
        inter_area = max(0, x2 - x1) * max(0, y2 - y1)
        small_area = (small_box[2] - small_box[0]) * (small_box[3] - small_box[1])
        
        return inter_area / float(small_area + 1e-6)

    def detect(self, image_path, text_queries, threshold=0.15):
        """
        1. Multi-product localization (YOLO Custom).
        2. Per-crop brand identification (YOLO-World).
        """
        image_pil = Image.open(image_path).convert("RGB")
        img_width, img_height = image_pil.size
        
        # Step 1: Detect individual products (The 'Where')
        results_yolo = self.product_detector.predict(image_path, conf=threshold, device=self.device, verbose=False)
        yolo_detections = []
        for box in results_yolo[0].boxes:
            yolo_detections.append({
                "bbox": box.xyxy[0].tolist(),
                "score": box.conf[0].item()
            })
            
        print(f"Localized {len(yolo_detections)} product boxes. Identifying brands on crops...")
        
        # Step 2: Set Classes for YOLO-World (The 'What')
        self.world_model.set_classes(text_queries)
        
        # Step 3: Classify each crop
        final_detections = []
        for i, y_det in enumerate(yolo_detections):
            bbox = y_det["bbox"]
            # Pad the crop slightly (10%) to give the model context
            pad_w = (bbox[2] - bbox[0]) * 0.1
            pad_h = (bbox[3] - bbox[1]) * 0.1
            
            crop_bbox = [
                max(0, bbox[0] - pad_w),
                max(0, bbox[1] - pad_h),
                min(img_width, bbox[2] + pad_w),
                min(img_height, bbox[3] + pad_h)
            ]
            
            crop_img = image_pil.crop(crop_bbox)
            
            # Run inference on crop
            # Higher confidence preferred for individual crops
            results_world = self.world_model.predict(crop_img, conf=0.01, device=self.device, verbose=False) 
            
            best_label = "unknown"
            max_score = 0
            all_nearby_labels = []
            
            for box in results_world[0].boxes:
                cls_id = int(box.cls[0].item())
                label = text_queries[cls_id]
                score = box.conf[0].item()
                all_nearby_labels.append({"label": label, "score": round(score, 3)})
                
                if score > max_score:
                    max_score = score
                    best_label = label
            
            final_detections.append({
                "bbox": bbox,
                "label": best_label,
                "score": y_det["score"],
                "vlm_info": all_nearby_labels
            })
            
            if (i+1) % 5 == 0:
                print(f"Processed {i+1}/{len(yolo_detections)} crops...")
                
        return final_detections
