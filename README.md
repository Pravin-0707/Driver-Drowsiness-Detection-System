# Driver Safeguard AI

**Driver Safeguard AI** is a real-time fatigue and drowsiness monitoring system built natively using Python, OpenCV, and dlib. It features a modern, enterprise-style Flask web dashboard for real-time telemetry streaming and analysis.

## Core Features
1. **Real-Time Drowsiness Detection:** Actively measures your Eye Aspect Ratio (EAR) mathematically to identify dangerous micro-sleeps or heavy blinking.
2. **Yawn Detection:** Monitors the geometric Mouth Aspect Ratio (MAR) to catch prolonged yawns indicating high fatigue.
3. **Head Tilt Tracking:** Computes the structural roll-angle between your eyes. Alerts if the driver's head tilts off-axis by more than 20 degrees continuously.
4. **Mobile IP Camera Support:** Ditch the standard webcam! Connect any mobile smart-phone camera acting over an IP network (like Android's "IP Webcam") seamlessly via the UI.
5. **Synthesized API Alarms:** Generates a penetrating, real-time alert siren utilizing raw Javascript Web Audio APIs, avoiding the need for clunky `.wav` files or permissions errors.
6. **Professional SaaS Dashboard:** Instead of raw OpenCV window popups dotted with blocky red text, the system securely renders its feeds onto a beautifully structured, dark-mode web console with clean SVG iconography and active System Event Logging.

## Installation
Ensure you have the required dependencies mapped out:
```bash
pip install -r requirements.txt
```
*Current Dependencies: `flask`, `opencv-python`, `dlib`, `numpy`*

> **Note:** The heavy machine-learning data file (`shape_predictor_68_face_landmarks.dat`) is structurally programmed to auto-download and extract itself cleanly the very first time you boot the server!

## How To Run
1. Execute the main Python file in your terminal:
   ```bash
   python mini.py
   ```
2. Open your web browser and navigate to the local portal:
   ```
   http://localhost:5000
   ```
3. In the initialization box, you can type your local Mobile IP camera (e.g. `http://192.168.1.100:8080`) or leave it entirely blank to utilize your local laptop Webcam 0 by default.
4. Click **Initialize System**. (This securely grants Chrome/Firefox the active permission context it needs to fire the emergency audio sirens if a trigger occurs).

## Internal Telemetry Thresholds
- **EAR:** 0.25 Base Limit (Consecutive Frames: 15)
- **MAR:** 0.50 Base Limit (Consecutive Frames: 10)
- **HEAD TILT:** 20.0 Degree Limit (Consecutive Frames: 10)

If any metric breaches standard deviation continuously across its designated frame buffer, the web dashboard will switch its respective panel to **Critical**, flush the video feed red, generate a log trace, and sound the synthesized alarm. 

---
*Built from scratch entirely driven by mathematical land-marking algorithms!*
