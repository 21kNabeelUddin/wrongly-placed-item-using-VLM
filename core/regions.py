import numpy as np

class RegionalSegmenter:
    """
    Groups products into horizontal shelf rows based on vertical alignment.
    """
    
    def __init__(self, threshold_factor=0.8):
        self.threshold_factor = threshold_factor
        self.rows = []

    def segment_into_rows(self, detections):
        """
        Group detections into rows based on vertical center positions.
        detections: List of dicts with 'bbox': [x1, y1, x2, y2]
        Returns a list of rows, where each row is a list of detections.
        """
        if not detections:
            return []
            
        # Calculate centroids and heights
        for det in detections:
            y1, y2 = det["bbox"][1], det["bbox"][3]
            det["cy"] = (y1 + y2) / 2
            det["height"] = y2 - y1
            
        # Sort by vertical center
        sorted_dets = sorted(detections, key=lambda x: x["cy"])
        
        # Determine clustering threshold (e.g., half the average product height)
        avg_height = np.mean([d["height"] for d in detections])
        threshold = avg_height * self.threshold_factor
        
        rows = []
        if sorted_dets:
            current_row = [sorted_dets[0]]
            for i in range(1, len(sorted_dets)):
                if abs(sorted_dets[i]["cy"] - np.mean([d["cy"] for d in current_row])) < threshold:
                    current_row.append(sorted_dets[i])
                else:
                    rows.append(current_row)
                    current_row = [sorted_dets[i]]
            rows.append(current_row)
            
        # Sort each row by X coordinate
        for i in range(len(rows)):
            rows[i] = sorted(rows[i], key=lambda x: x["bbox"][0])
            
        return rows

if __name__ == "__main__":
    # Mock test
    mock_dets = [
        {"bbox": [10, 10, 50, 50], "label": "p1"}, # Row 1
        {"bbox": [60, 12, 100, 52], "label": "p2"}, # Row 1
        {"bbox": [10, 200, 50, 250], "label": "p3"}, # Row 2
        {"bbox": [60, 210, 100, 260], "label": "p4"}  # Row 2
    ]
    segmenter = RegionalSegmenter()
    rows = segmenter.segment_into_rows(mock_dets)
    print(f"Detected {len(rows)} rows.")
    for i, row in enumerate(rows):
        print(f"Row {i+1}: {[d['label'] for d in row]}")
