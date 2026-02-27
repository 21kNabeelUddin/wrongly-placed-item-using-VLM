import numpy as np

class ComplianceEngine:
    """
    Performs a 3-step shelf audit: Row Segmentation, Wrong Placement, 
    Incorrect Placement, and Empty Space Detection.
    """
    
    def __init__(self, planogram_rules):
        self.rules = {r["row_id"]: r["allowed_classes"] for r in planogram_rules}

    def audit(self, rows):
        """
        Executes the audit steps:
        1. Incorrect: Physical orientation (laying down/90-deg).
        2. Wrongly Placed: Planogram mismatch.
        """
        incorrect = []      # Physical orientation issues (Yellow)
        wrongly_placed = [] # Planogram mismatches (Red)
        correct = []        # Correctly placed items (Green)
        empty_spaces = []   # Skipped for now
        
        for row_idx, row_dets in enumerate(rows):
            row_num = row_idx + 1
            allowed = self.rules.get(row_num, [])
            
            for i, det in enumerate(row_dets):
                bbox_id = f"BBOX_R{row_num}_{i}"
                det["bbox_id"] = bbox_id
                bbox = det["bbox"]
                label = det["label"].lower()
                
                # --- STEP 1: Incorrect Orientation (Physical) ---
                w = bbox[2] - bbox[0]
                h = bbox[3] - bbox[1]
                
                # Check for "Laying Down" (Significant orientation issue)
                is_orientation_ok = True
                if w > 1.5 * h:
                    incorrect.append({
                        "bbox_id": bbox_id,
                        "bbox": bbox,
                        "reason": "product is laying down or perpendicular (incorrect orientation)",
                        "confidence": "HIGH"
                    })
                    is_orientation_ok = False
                
                # --- STEP 2: Wrongly Placed (Planogram Mismatch) ---
                is_compliant = False
                found_labels = [label]
                vlm_info = det.get("vlm_info", [])
                for v in vlm_info:
                    found_labels.append(v["label"].lower())
                
                # Match against planogram
                if not allowed:
                    is_compliant = True 
                else:
                    for allowed_class in allowed:
                        allowed_tokens = set(allowed_class.split())
                        # Brand enforcement: if a major brand is in rule, it MUST be in detection
                        major_brands = {"lays", "pepsi", "doritos", "cheetos", "pretzels", "popcorn", "kelloggs", "nestle"}
                        required_brands = allowed_tokens.intersection(major_brands)
                        forbidden_brands = major_brands - required_brands
                        
                        found_any_brand = False
                        found_forbidden = False
                        found_required = False
                        
                        for f_label in found_labels:
                            found_tokens = set(f_label.split())
                            brands_in_label = found_tokens.intersection(major_brands)
                            
                            # Brand Logic: Only trust 'pure' labels with at most ONE major brand
                            if len(brands_in_label) <= 1:
                                # 1. Check for required brands
                                if not required_brands or (required_brands.intersection(found_tokens)):
                                    found_required = True
                                    
                                # 2. Check for forbidden brands (Strict Exclusion)
                                if forbidden_brands.intersection(found_tokens):
                                    found_forbidden = True
                                
                            # 3. meaningful overlap check for generic matches (always checked)
                            overlap = allowed_tokens.intersection(found_tokens)
                            meaningful_overlap = overlap - {"a", "an", "the", "of", "and", "or", "product", "item", "retail", "bottle", "can", "bag", "snack", "drink", "cereal", "box"}
                            
                            if meaningful_overlap:
                                found_any_brand = True

                        # Evaluation: 
                        # - Must have required brand (if any required)
                        # - Must NOT have any forbidden brands
                        # - Must have meaningful overlap
                        if found_required and not found_forbidden and found_any_brand:
                            is_compliant = True
                            break
                            
                        if is_compliant: break
                
                if not is_compliant:
                    wrongly_placed.append({
                        "bbox_id": bbox_id,
                        "bbox": bbox,
                        "label_found": label,
                        "vlm_candidates": vlm_info,
                        "reason": f"product does not belong in Row {row_num} (Expected: {allowed})",
                        "confidence": "HIGH"
                    })
                elif is_orientation_ok:
                    correct.append({
                        "bbox_id": bbox_id,
                        "bbox": bbox, 
                        "label": label,
                        "vlm_candidates": vlm_info
                    })
        
        return {
            "incorrect": incorrect,
            "wrongly_placed": wrongly_placed,
            "correct": correct,
            "empty_spaces": empty_spaces,
            "summary": {
                "rows_detected": len(rows),
                "incorrect_count": len(incorrect),
                "wrongly_placed_count": len(wrongly_placed),
                "correct_count": len(correct),
                "empty_space_count": len(empty_spaces)
            }
        }
