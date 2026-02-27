import json
import cv2
import os
from core.planogram import PlanogramParser
from core.regions import RegionalSegmenter
from core.detector import GroundedDetector
from core.compliance import ComplianceEngine
from utils.visualization import draw_audit_results, draw_rows
from utils.validation import validate_inputs

def run_shelf_audit(image_path, planogram_text, output_dir="audit_output"):
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    # 1. Validation
    success, msg = validate_inputs(image_path, planogram_text)
    if not success:
        print(msg)
        return
    
    # 2. Parse Planogram
    print("Parsing planogram rules...")
    parser = PlanogramParser(planogram_text)
    rules = parser.parse()
    
    # 3. Object Detection (GPU)
    print("Detecting individual products on GPU...")
    # Descriptive prompts for flavors as requested
    flavor_prompts = [
        "nestle cereal",
        "kelloggs cereal",
        "nestle brand",
        "kelloggs brand"
    ]
    
    # Extract unique categories from planogram and merge with flavor prompts
    all_cats = set()
    for rule in rules:
        for cat in rule["allowed_classes"]:
            all_cats.add(cat.strip().lower())
    
    text_queries = list(all_cats.union(set(flavor_prompts)))
    
    detector = GroundedDetector() 
    detections = detector.detect(image_path, text_queries, threshold=0.15)
    
    if not detections:
        print("No products detected.")
        return
    
    # 4. Row Segmentation
    print("Segmenting rows based on vertical alignment...")
    segmenter = RegionalSegmenter()
    rows = segmenter.segment_into_rows(detections)
    
    # Save row visualization
    draw_rows(image_path, rows, f"{output_dir}/shelf_rows.jpg")
    
    # 5. Comprehensive Audit
    print("Executing 3-step audit...")
    engine = ComplianceEngine(rules)
    audit_results = engine.audit(rows)
    
    # 6. Formatting & Output
    # Create a copy for the strict JSON (removing internal 'bbox' fields if specified, 
    # but we'll KEEP them in the machine report for utility)
    
    # Save Final Strict JSON
    report_path = f"{output_dir}/audit_report.json"
    with open(report_path, "w") as f:
        json.dump(audit_results, f, indent=4)
    
    # 7. Visualization
    vis_path = f"{output_dir}/annotated_shelf_audit.jpg"
    draw_audit_results(image_path, audit_results, vis_path)
    
    print(f"\nAudit complete! ")
    print(f"- Strict JSON Report: {report_path}")
    print(f"- Annotated Image: {vis_path}")
    print(json.dumps(audit_results["summary"], indent=4))
    
    return audit_results

if __name__ == "__main__":
    # Example for image 1.jpeg
    planogram_1 = """
    1. row 1 should have pepsi bottles and pepsi cans 
    2. row 2 should have lays drink and lays chips 
    3. row 3 should have lays chips 
    4. row 4 should have doritoes, cheetos, pretzels and popcorn
    """
    # run_shelf_audit("input/1.jpeg", planogram_1)
