import cv2
import numpy as np

def draw_audit_results(image_path, audit_results, output_path="audit_result_shelf.jpg"):
    """
    Draws audit results on the image.
    Red for Wrong/Incorrect, Blue for Empty Spaces.
    """
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not read image at {image_path}")
        
    # Color mapping (BGR)
    COLOR_VIOLATION = (0, 0, 255) # Red (Wrongly Placed)
    COLOR_PHYSICAL = (0, 255, 255) # Yellow (Incorrect Orientation)
    COLOR_CORRECT = (0, 255, 0)    # Green
    COLOR_EMPTY = (255, 0, 0)      # Blue
    
    drawn_bboxes = set()

    # 1. Draw Correct (Green) - Draw first
    for res in audit_results.get("correct", []):
        bbox = [int(v) for v in res["bbox"]]
        cv2.rectangle(image, (bbox[0], bbox[1]), (bbox[2], bbox[3]), COLOR_CORRECT, 1)
        cv2.putText(image, "CORRECT", (bbox[0] + 5, bbox[1] + 15), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLOR_CORRECT, 1)
        drawn_bboxes.add(tuple(bbox))

    # 2. Draw Wrongly Placed (Red - Planogram Violation)
    for res in audit_results.get("wrongly_placed", []):
        bbox = [int(v) for v in res["bbox"]]
        cv2.rectangle(image, (bbox[0], bbox[1]), (bbox[2], bbox[3]), COLOR_VIOLATION, 3)
        cv2.putText(image, "WRONGLY PLACED", (bbox[0], bbox[1] - 10), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_VIOLATION, 2)
        drawn_bboxes.add(tuple(bbox))

    # 3. Draw Incorrect Orientation (Yellow - Physical Issue)
    for res in audit_results.get("incorrect", []):
        bbox = [int(v) for v in res["bbox"]]
        # If it was already marked Red, we can still highlight it Yellow or skip. 
        # User wants both Red and Yellow distinct. We'll draw Yellow on top of Red or Green if it's incorrect.
        cv2.rectangle(image, (bbox[0], bbox[1]), (bbox[2], bbox[3]), COLOR_PHYSICAL, 2)
        cv2.putText(image, "INCORRECT", (bbox[0], bbox[3] + 20), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, COLOR_PHYSICAL, 2)

    # 4. Draw Empty Spaces (Blue)
    for res in audit_results.get("empty_spaces", []):
        bbox = [int(v) for v in res["bbox"]]
        x1, y1, x2, y2 = bbox
        cv2.rectangle(image, (x1, y1), (x2, y2), COLOR_EMPTY, 1)
        cv2.putText(image, "EMPTY", (x1 + 5, y1 + 15), 
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLOR_EMPTY, 1)
    
    cv2.imwrite(output_path, image)
    print(f"Audit visualization saved to {output_path}")

def draw_rows(image_path, rows, output_path="shelf_rows.jpg"):
    """
    Utility to visualize the dynamic row grouping.
    """
    image = cv2.imread(image_path)
    if image is None:
        return
        
    colors = [(255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (255, 0, 255)]
    for i, row in enumerate(rows):
        color = colors[i % len(colors)]
        for det in row:
            bbox = [int(v) for v in det["bbox"]]
            cv2.rectangle(image, (bbox[0], bbox[1]), (bbox[2], bbox[3]), color, 2)
        
        # Draw average row line
        if row:
            avg_cy = int(np.mean([d["cy"] for d in row]))
            cv2.line(image, (0, avg_cy), (image.shape[1], avg_cy), color, 1)
            cv2.putText(image, f"Row {i+1}", (10, avg_cy - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
            
    cv2.imwrite(output_path, image)
