from ultralytics import YOLO
# YOLO detection
model = YOLO(r"yolo_model\best (3).pt")
results = model.predict(r"static\capture\gesture_20250417_114249.jpg", conf=0.4,save=True)

# Process detection results
for result in results:
    boxes = result.boxes
    for box in boxes:
        cls_id = int(box.cls[0])
        label = model.names[cls_id]
        confidence = float(box.conf[0])
        print(f"Detected: {label} ({confidence:.2f})")