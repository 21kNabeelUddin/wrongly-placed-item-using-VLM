from ultralytics import YOLOWorld
try:
    model = YOLOWorld("yolo11s-world.pt")
    print("Download successful")
except Exception as e:
    print(f"Failed to download v11, trying v8: {e}")
    model = YOLOWorld("yolov8s-world.pt")
    print("V8 Download successful")
