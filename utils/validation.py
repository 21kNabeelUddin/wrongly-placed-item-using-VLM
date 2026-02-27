import os

def validate_inputs(image_path, planogram_text):
    """
    Performs sanity checks on the inputs.
    """
    if not os.path.exists(image_path):
        return False, f"Error: Image file not found at {image_path}"
    
    if not planogram_text or len(planogram_text.strip()) < 5:
        return False, "Error: Planogram text is empty or too short."
    
    return True, "Validation successful."

def check_detections(detections):
    """
    Verifies if any objects were detected.
    """
    if not detections:
        print("Warning: No products were detected on the shelf. Check lighting or thresholds.")
        return False
    return True
