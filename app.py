from flask import Flask, render_template, Response, jsonify, request
import cv2
from ultralytics import YOLO
import subprocess
import json
import os
from datetime import datetime
import atexit  # To handle cleanup during shutdown

app = Flask(__name__)

# Define capture folder for saving images
CAPTURE_FOLDER = 'static/capture'
if not os.path.exists(CAPTURE_FOLDER):
    os.makedirs(CAPTURE_FOLDER)
app.config['CAPTURE_FOLDER'] = CAPTURE_FOLDER

# Load YOLO model for gesture detection
model = YOLO('yolo_model/best (3).pt')

# Load gesture to app mapping
with open('utils/gestures.json', 'r') as f:
    gesture_app_map = json.load(f)

camera = None
is_camera_active = False
last_detected_gesture = None

# Helper function to format app commands correctly
def format_app_command(app_cmd):
    if app_cmd.startswith("http"):
        return ['start', '', app_cmd], True  # Launch in browser
    elif app_cmd in ["notepad", "calc", "cmd", "chrome", "snippingtool", "taskmgr"]:
        return [app_cmd], False
    elif app_cmd.startswith("microsoft.windows.camera:"):
        return ["start", "", app_cmd], True
    elif app_cmd.endswith(".exe"):
        return [app_cmd], True
    else:
        return ["start", "", app_cmd], True

# Function to launch the app based on detected gesture
def launch_app(gesture_name):
    app_cmd = gesture_app_map.get(gesture_name)

    if app_cmd:
        print(f'Launching: {app_cmd}')
        try:
            # If it's a URL
            if app_cmd.startswith('http'):
                subprocess.Popen(['start', '', app_cmd], shell=True)

            # If it's a known Windows app
            elif app_cmd in ["cmd", "notepad", "calc", "taskmgr", "snippingtool"]:
                subprocess.Popen([app_cmd], shell=True)

            # If it's a Windows URI (like camera)
            elif app_cmd.startswith("microsoft.windows.camera:"):
                subprocess.Popen(['start', '', app_cmd], shell=True)

            # If it's a browser
            elif app_cmd == "chrome":
                subprocess.Popen(["chrome.exe"], shell=True)

            else:
                subprocess.Popen([app_cmd], shell=True)

        except Exception as e:
            print(f"Error launching app: {e}")

# Route for rendering the index page
@app.route('/')
def index():
    return render_template('index.html', gesture_detected=None, app_launched=None, gesture_app_map=gesture_app_map)

# Route for starting the camera
@app.route('/start_camera')
def start_camera():
    global camera, is_camera_active
    if not is_camera_active:
        camera = cv2.VideoCapture(0)
        is_camera_active = True
    return jsonify({"camera_status": "started"})

# Function to generate video frames for live preview
def generate_frames():
    global camera
    while True:
        if camera is None:
            continue
        success, frame = camera.read()
        if not success:
            break
        ret, buffer = cv2.imencode('.jpg', frame)
        frame_bytes = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

# Route for live video feed
@app.route('/video_feed')
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

# Route to handle gesture capture and app launching
@app.route('/capture', methods=['POST'])
def capture():
    global camera, last_detected_gesture
    last_detected_gesture = None

    try:
        if 'image' in request.files:
            image_file = request.files['image']
            filename = f'gesture_{datetime.now().strftime("%Y%m%d_%H%M%S")}.jpg'
            filepath = os.path.join(app.config['CAPTURE_FOLDER'], filename)
            image_file.save(filepath)
            print(f'Uploaded image saved at: {filepath}')
        else:
            success, frame = camera.read()
            if not success:
                return 'Failed to capture image', 500
            filename = f'gesture_{datetime.now().strftime("%Y%m%d_%H%M%S")}.jpg'
            filepath = os.path.join(app.config['CAPTURE_FOLDER'], filename)
            cv2.imwrite(filepath, frame)
            print(f'Captured image saved at: {filepath}')
    except Exception as e:
        return f"Error processing image: {str(e)}", 500

    # Detect gesture using the YOLO model
    results = model.predict(filepath, conf=0.5)
    for result in results:
        boxes = result.boxes
        for box in boxes:
            cls_id = int(box.cls[0])
            label = model.names[cls_id]
            confidence = float(box.conf[0])
            print(f"Detected: {label} ({confidence:.2f})")
            last_detected_gesture = label
            launch_app(label)

    gesture_msg = last_detected_gesture if last_detected_gesture else "No gesture detected"
    app_name = gesture_app_map.get(last_detected_gesture, None)
    return render_template('index.html', gesture_detected=gesture_msg, app_launched=app_name, gesture_app_map=gesture_app_map)

# Route to stop the camera
@app.route('/stop_camera')
def stop_camera():
    global camera, is_camera_active
    if camera is not None:
        camera.release()
        camera = None
        is_camera_active = False
    return jsonify({"camera_status": "stopped"})

# Cleanup function to release camera
def release_camera():
    global camera
    if camera is not None:
        camera.release()
        print("Camera released")

# Register cleanup function with atexit
atexit.register(release_camera)

# Perform setup before first request (direct execution)
def setup_app():
    print("Setup logic before any request handling.")
    # Place any initialization code here (before requests)

# Run setup before handling any requests by calling setup_app manually
with app.app_context():
    setup_app()

# Run the Flask app
if __name__ == '__main__':
    app.run(debug=True)
