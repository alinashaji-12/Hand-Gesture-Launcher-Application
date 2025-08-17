import cv2
from ultralytics import YOLO
import subprocess
import json


# Load your YOLOv8 model (adjust path to your best.pt)
model = YOLO('yolo_model/best (1).pt')

# Mapping gestures to apps or links
# Load gesture-to-app mapping from JSON file
with open(r'utils\gestures.json', 'r') as f:
    gesture_app_map = json.load(f)


# Launch app based on gesture
def launch_app(gesture_name):
    app = gesture_app_map.get(gesture_name)
    if app:
        subprocess.Popen(app, shell=True)
        print(f'Launched: {app}')

# Stream video frames with detection
def gen_frames():
    cap = cv2.VideoCapture(0)

    while True:
        success, frame = cap.read()
        if not success:
            break

        # Perform detection
        results = model.predict(frame, conf=0.6)

        # Draw detections
        for result in results:
            boxes = result.boxes
            for box in boxes:
                cls_id = int(box.cls[0])
                confidence = float(box.conf[0])
                label = model.names[cls_id]
                print(f'Detected: {label} ({confidence:.2f})')

                # Draw rectangle & label
                xyxy = box.xyxy[0].cpu().numpy().astype(int)
                cv2.rectangle(frame, (xyxy[0], xyxy[1]), (xyxy[2], xyxy[3]), (0, 255, 0), 2)
                cv2.putText(frame, label, (xyxy[0], xyxy[1]-10), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0,255,0), 2)

                # Launch app for detected gesture
                launch_app(label)

        # Encode frame for streaming
        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()

        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

    cap.release()
