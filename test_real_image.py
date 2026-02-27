from main import run_shelf_audit
import os

# Cereal planogram for 3.jpeg
planogram_3 = """
1. row 1 should have kelloggs cereal
2. row 2 should have nestle cereal
3. row 3 should have nestle cereal 
"""

if __name__ == "__main__":
    image_path = "input/3.jpeg"
    output_dir = "audit_results_final"
    
    # We remove old outputs to be clean
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    print(f"Starting audit on {image_path} using YOLO + GDINO...")
    run_shelf_audit(image_path, planogram_3, output_dir=output_dir)
