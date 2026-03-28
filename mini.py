import os
import cv2
import dlib
import math
import numpy as np
import urllib.request
import urllib.parse
import bz2
from flask import Flask, render_template_string, Response, jsonify, request

app = Flask(__name__)

# Constants
EAR_THRESHOLD = 0.25
EAR_CONSEC_FRAMES = 15
MAR_THRESHOLD = 0.5  # Modified threshold for normalized MAR
MAR_CONSEC_FRAMES = 10
TILT_THRESHOLD = 20.0
TILT_CONSEC_FRAMES = 10

# Globals for state
frame_counter_ear = 0
frame_counter_mar = 0
frame_counter_tilt = 0
drowsy_alert = False
yawn_alert = False
tilt_alert = False
current_ear = 0.0
current_mar = 0.0
current_tilt = 0.0

# Download necessary files if they don't exist
DLIB_MODEL_FILE = "shape_predictor_68_face_landmarks.dat"
DLIB_URL = "http://dlib.net/files/shape_predictor_68_face_landmarks.dat.bz2"

def ensure_models():
    if not os.path.exists(DLIB_MODEL_FILE):
        print(f"Downloading {DLIB_MODEL_FILE} (this might take a few minutes)...")
        bz2_file = DLIB_MODEL_FILE + ".bz2"
        urllib.request.urlretrieve(DLIB_URL, bz2_file)
        print(f"Extracting {bz2_file}...")
        with bz2.BZ2File(bz2_file, 'rb') as source, open(DLIB_MODEL_FILE, 'wb') as dest:
            dest.write(source.read())
        os.remove(bz2_file)
        print("Download and extraction complete.")

ensure_models()

# Initialize dlib's face detector and shape predictor
print("Loading dlib active models...")
detector = dlib.get_frontal_face_detector()
predictor = dlib.shape_predictor(DLIB_MODEL_FILE)

# Define landmark indices
# Left eye: 42-47, Right eye: 36-41, Mouth: 48-67
LEFT_EYE_START, LEFT_EYE_END = 42, 48
RIGHT_EYE_START, RIGHT_EYE_END = 36, 42
MOUTH_START, MOUTH_END = 48, 68

def eye_aspect_ratio(eye):
    A = math.dist(eye[1], eye[5])
    B = math.dist(eye[2], eye[4])
    C = math.dist(eye[0], eye[3])
    ear = (A + B) / (2.0 * C)
    return ear

def mouth_aspect_ratio(mouth):
    A = math.dist(mouth[13], mouth[19])  # 61, 67
    B = math.dist(mouth[14], mouth[18])  # 62, 66
    C = math.dist(mouth[15], mouth[17])  # 63, 65
    D = math.dist(mouth[0], mouth[6])   # 48, 54
    
    if D == 0:
        return 0
    mar = (A + B + C) / (3.0 * D)
    return mar

def generate_frames(camera_src=0):
    global frame_counter_ear, frame_counter_mar, frame_counter_tilt
    global drowsy_alert, yawn_alert, tilt_alert
    global current_ear, current_mar, current_tilt
    
    cap = cv2.VideoCapture(camera_src)
    
    while True:
        success, frame = cap.read()
        if not success:
            break
            
        frame = cv2.resize(frame, (640, 480))
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        
        faces = detector(gray, 0)
        
        for face in faces:
            landmarks = predictor(gray, face)
            landmarks_np = np.zeros((68, 2), dtype="int")
            for i in range(0, 68):
                landmarks_np[i] = (landmarks.part(i).x, landmarks.part(i).y)
                
            left_eye = landmarks_np[LEFT_EYE_START:LEFT_EYE_END]
            right_eye = landmarks_np[RIGHT_EYE_START:RIGHT_EYE_END]
            mouth = landmarks_np[MOUTH_START:MOUTH_END]
            
            left_ear = eye_aspect_ratio(left_eye)
            right_ear = eye_aspect_ratio(right_eye)
            ear = (left_ear + right_ear) / 2.0
            
            mar = mouth_aspect_ratio(mouth)
            
            # Update globals for frontend text updates
            current_ear = ear
            current_mar = mar
            
            # Calculate Head Tilt (Roll angle)
            dy = landmarks_np[45][1] - landmarks_np[36][1]
            dx = landmarks_np[45][0] - landmarks_np[36][0]
            if dx == 0: dx = 0.001
            tilt_angle = abs(np.degrees(np.arctan2(dy, dx)))
            current_tilt = tilt_angle
            
            if tilt_angle > TILT_THRESHOLD:
                frame_counter_tilt += 1
                if frame_counter_tilt >= TILT_CONSEC_FRAMES:
                    tilt_alert = True
            else:
                frame_counter_tilt = 0
                tilt_alert = False

            # Visualize (Keep contours for clean tech look, removed text)
            left_eye_hull = cv2.convexHull(left_eye)
            right_eye_hull = cv2.convexHull(right_eye)
            mouth_hull = cv2.convexHull(mouth)
            
            cv2.drawContours(frame, [left_eye_hull], -1, (0, 255, 255), 1)
            cv2.drawContours(frame, [right_eye_hull], -1, (0, 255, 255), 1)
            cv2.drawContours(frame, [mouth_hull], -1, (0, 255, 0), 1)
            
            if ear < EAR_THRESHOLD:
                frame_counter_ear += 1
                if frame_counter_ear >= EAR_CONSEC_FRAMES:
                    drowsy_alert = True
            else:
                frame_counter_ear = 0
                drowsy_alert = False
                
            if mar > MAR_THRESHOLD:
                frame_counter_mar += 1
                if frame_counter_mar >= MAR_CONSEC_FRAMES:
                    yawn_alert = True
            else:
                frame_counter_mar = 0
                yawn_alert = False

        ret, buffer = cv2.imencode('.jpg', frame)
        frame = buffer.tobytes()
        yield (b'--frame\r\n'
               b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

@app.route('/video_feed')
def video_feed():
    src = request.args.get('src', '0')
    if src == '0':
        src = 0
    else:
        # Many IP Camera apps (like IP Webcam) require the '/video' endpoint, not just the root IP.
        parsed = urllib.parse.urlparse(src)
        if parsed.path in ['', '/']:
            src = src.rstrip('/') + '/video'
            
    return Response(generate_frames(src), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/status')
def status():
    global drowsy_alert, yawn_alert, tilt_alert
    global current_ear, current_mar, current_tilt
    return jsonify({
        'drowsy': drowsy_alert,
        'yawn': yawn_alert,
        'tilt': tilt_alert,
        'ear': current_ear,
        'mar': current_mar,
        'tilt_val': current_tilt
    })

HTML_TEMPLATE = """
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Driver Monitoring System</title>
    <link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap" rel="stylesheet">
    <style>
        :root {
            --bg-base: #111827;
            --bg-panel: #1f2937;
            --border-muted: #374151;
            --text-main: #f9fafb;
            --text-muted: #9ca3af;
            --accent: #2563eb;
            --accent-hover: #1d4ed8;
            --success: #10b981;
            --danger: #ef4444;
            --danger-bg: rgba(239, 68, 68, 0.1);
        }

        * {
            box-sizing: border-box;
            margin: 0;
            padding: 0;
        }

        body {
            font-family: 'Inter', -apple-system, sans-serif;
            background-color: var(--bg-base);
            color: var(--text-main);
            display: flex;
            flex-direction: column;
            min-height: 100vh;
            -webkit-font-smoothing: antialiased;
        }

        header {
            background-color: var(--bg-panel);
            border-bottom: 1px solid var(--border-muted);
            padding: 16px 32px;
            display: flex;
            justify-content: space-between;
            align-items: center;
        }

        .header-brand {
            font-size: 1.25rem;
            font-weight: 600;
            display: flex;
            align-items: center;
            gap: 12px;
        }

        .header-brand svg {
            color: var(--accent);
        }
        
        .header-meta {
            font-size: 0.875rem;
            color: var(--text-muted);
            display: flex;
            gap: 24px;
        }

        .status-dot {
            height: 8px;
            width: 8px;
            background-color: var(--success);
            border-radius: 50%;
            display: inline-block;
            margin-right: 6px;
        }

        main {
            padding: 32px;
            flex-grow: 1;
            display: grid;
            grid-template-columns: 2fr 1fr;
            gap: 24px;
            max-width: 1400px;
            margin: 0 auto;
            width: 100%;
        }

        .panel {
            background-color: var(--bg-panel);
            border: 1px solid var(--border-muted);
            border-radius: 8px;
            overflow: hidden;
            display: flex;
            flex-direction: column;
        }

        .panel-header {
            padding: 16px 20px;
            border-bottom: 1px solid var(--border-muted);
            font-weight: 600;
            font-size: 0.875rem;
            text-transform: uppercase;
            letter-spacing: 0.05em;
            color: var(--text-muted);
            display: flex;
            justify-content: space-between;
            align-items: center;
        }

        .video-wrapper {
            position: relative;
            background-color: #000;
            min-height: 480px;
            display: flex;
            align-items: center;
            justify-content: center;
            flex-grow: 1;
        }

        .video-feed {
            width: 100%;
            height: auto;
            display: none;
        }
        
        .video-wrapper.alert {
            box-shadow: inset 0 0 0 4px var(--danger);
        }

        #startScreen {
            position: absolute;
            top: 0; left: 0; right: 0; bottom: 0;
            display: flex;
            flex-direction: column;
            align-items: center;
            justify-content: center;
            background-color: rgba(17, 24, 39, 0.8);
            z-index: 10;
        }

        #startScreen p {
            color: var(--text-muted);
            margin-bottom: 24px;
            font-size: 0.875rem;
        }

        .btn {
            background-color: var(--accent);
            color: #fff;
            border: none;
            padding: 10px 24px;
            border-radius: 6px;
            font-weight: 500;
            font-size: 0.875rem;
            cursor: pointer;
            transition: background-color 0.2s;
            display: inline-flex;
            align-items: center;
            gap: 8px;
        }

        .btn:hover {
            background-color: var(--accent-hover);
        }
        .btn svg {
            width: 16px;
            height: 16px;
        }

        .metrics-grid {
            display: flex;
            flex-direction: column;
            gap: 16px;
            padding: 20px;
        }

        .metric-card {
            background-color: var(--bg-base);
            border: 1px solid var(--border-muted);
            border-radius: 6px;
            padding: 16px;
            display: flex;
            align-items: flex-start;
            gap: 16px;
            transition: border-color 0.2s, background-color 0.2s;
        }

        .metric-card.danger {
            background-color: var(--danger-bg);
            border-color: var(--danger);
        }
        
        .metric-icon {
            color: var(--text-muted);
            padding: 8px;
            background-color: var(--bg-panel);
            border-radius: 6px;
            border: 1px solid var(--border-muted);
        }
        .metric-card.danger .metric-icon {
            color: var(--danger);
            border-color: var(--danger);
            background-color: rgba(239, 68, 68, 0.2);
        }

        .metric-content {
            flex-grow: 1;
        }

        .metric-title {
            font-size: 0.875rem;
            font-weight: 500;
            color: var(--text-muted);
            margin-bottom: 4px;
        }

        .metric-status {
            font-size: 1.125rem;
            font-weight: 600;
            color: var(--text-main);
        }
        .metric-card.danger .metric-status {
            color: var(--danger);
        }

        .metric-value-wrapper {
            margin-top: 12px;
            display: flex;
            align-items: center;
            justify-content: space-between;
            font-family: 'Menlo', 'Monaco', 'Courier New', monospace;
            font-size: 0.875rem;
            background: var(--bg-panel);
            padding: 8px 12px;
            border-radius: 4px;
            border: 1px solid var(--border-muted);
        }
        .metric-card.danger .metric-value-wrapper {
            border-color: rgba(239, 68, 68, 0.5);
        }

        .value-label {
            color: var(--text-muted);
            font-size: 0.75rem;
        }

        .value-data {
            color: var(--accent);
            font-weight: 600;
        }
        
        .sys-log {
            padding: 20px;
            font-family: 'Menlo', 'Monaco', 'Courier New', monospace;
            font-size: 0.75rem;
            color: var(--text-muted);
            background-color: var(--bg-base);
            border-top: 1px solid var(--border-muted);
            height: 150px;
            overflow-y: auto;
            flex-grow: 1;
        }
        .sys-log p {
            margin-bottom: 4px;
        }

        @media (max-width: 1024px) {
            main {
                grid-template-columns: 1fr;
            }
        }
    </style>
</head>
<body>

    <header>
        <div class="header-brand">
            <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"></path></svg>
            Driver Monitoring System
        </div>
        <div class="header-meta">
            <span><span class="status-dot"></span>System Online</span>
            <span>v1.2.0</span>
        </div>
    </header>

    <main>
        <div class="panel">
            <div class="panel-header">
                <span>Camera Feed</span>
                <span id="feedStatus" style="color: var(--danger);">Inactive</span>
            </div>
            <div class="video-wrapper" id="videoWrapper">
                <div id="startScreen">
                    <p>Camera feed requires manual initialization.</p>
                    <div style="margin-bottom: 20px; text-align: center;">
                        <input type="text" id="camSource" placeholder="Optional: IP Camera URL (e.g. http://192.168.1.5:8080/video)" style="width: 360px; padding: 10px; border-radius: 4px; border: 1px solid var(--border-muted); background: var(--bg-base); color: var(--text-main); font-family: 'Inter', sans-serif; font-size: 0.875rem;">
                        <div style="font-size: 0.75rem; color: var(--text-muted); margin-top: 6px;">Leave blank to use default local webcam (0).</div>
                    </div>
                    <button class="btn" id="startBtn">
                        <svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="5 3 19 12 5 21 5 3"></polygon></svg>
                        Initialize System
                    </button>
                </div>
                <img src="" class="video-feed" id="videoFeed" alt="Video Feed">
            </div>
        </div>

        <div class="panel">
            <div class="panel-header">
                <span>Telemetry</span>
                <span>Active</span>
            </div>
            <div class="metrics-grid">
                
                <div class="metric-card" id="drowsyCard">
                    <div class="metric-icon">
                        <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M1 12s4-8 11-8 11 8 11 8-4 8-11 8-11-8-11-8z"></path><circle cx="12" cy="12" r="3"></circle></svg>
                    </div>
                    <div class="metric-content">
                        <div class="metric-title">Drowsiness (EAR)</div>
                        <div class="metric-status" id="drowsyStatus">Standby</div>
                        <div class="metric-value-wrapper">
                            <span class="value-label">Current Ratio</span>
                            <span class="value-data" id="earValue">0.000</span>
                        </div>
                    </div>
                </div>

                <div class="metric-card" id="yawnCard">
                    <div class="metric-icon">
                        <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polyline points="22 12 18 12 15 21 9 3 6 12 2 12"></polyline></svg>
                    </div>
                    <div class="metric-content">
                        <div class="metric-title">Yawn (MAR)</div>
                        <div class="metric-status" id="yawnStatus">Standby</div>
                        <div class="metric-value-wrapper">
                            <span class="value-label">Current Ratio</span>
                            <span class="value-data" id="marValue">0.000</span>
                        </div>
                    </div>
                </div>

                <div class="metric-card" id="tiltCard">
                    <div class="metric-icon">
                        <svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"></circle><line x1="22" y1="12" x2="18" y2="12"></line><line x1="6" y1="12" x2="2" y2="12"></line><line x1="12" y1="6" x2="12" y2="2"></line><line x1="12" y1="22" x2="12" y2="18"></line></svg>
                    </div>
                    <div class="metric-content">
                        <div class="metric-title">Head Pose (Tilt)</div>
                        <div class="metric-status" id="tiltStatus">Standby</div>
                        <div class="metric-value-wrapper">
                            <span class="value-label">Roll Angle</span>
                            <span class="value-data"><span id="tiltValue">0.0</span>°</span>
                        </div>
                    </div>
                </div>

            </div>
            
            <div class="panel-header" style="border-top: 1px solid var(--border-muted); border-bottom: none;">
                System Event Log
            </div>
            <div class="sys-log" id="sysLog">
                <p>> System initialized.</p>
                <p>> Awaiting camera feed connection...</p>
            </div>
        </div>
    </main>

    <script>
        let audioCtx = new (window.AudioContext || window.webkitAudioContext)();
        let oscillator = null;
        let isPlaying = false;
        let isMonitoring = false;
        let pollInterval = null;
        
        let currentState = { drowsy: false, yawn: false, tilt: false };

        function logEvent(msg) {
            const log = document.getElementById('sysLog');
            const time = new Date().toLocaleTimeString();
            const p = document.createElement('p');
            p.innerText = `> [${time}] ${msg}`;
            log.prepend(p);
        }

        document.getElementById('startBtn').addEventListener('click', () => {
            if (audioCtx.state === 'suspended') {
                audioCtx.resume();
            }
            
            let tempOsc = audioCtx.createOscillator();
            let tempGain = audioCtx.createGain();
            tempGain.gain.value = 0;
            tempOsc.connect(tempGain);
            tempGain.connect(audioCtx.destination);
            tempOsc.start(0);
            tempOsc.stop(0.01);
            
            let camSrc = document.getElementById('camSource').value.trim();
            if (camSrc === "") {
                camSrc = "0";
            }
            
            document.getElementById('startScreen').style.display = 'none';
            const videoFeed = document.getElementById('videoFeed');
            videoFeed.src = "/video_feed?src=" + encodeURIComponent(camSrc);
            videoFeed.style.display = 'block';
            
            document.getElementById('feedStatus').innerText = 'Live';
            document.getElementById('feedStatus').style.color = 'var(--success)';
            
            logEvent("Camera feed connected. Monitoring actively.");
            
            isMonitoring = true;
            pollInterval = setInterval(fetchStatus, 300);
        });

        function playAlarm() {
            if (isPlaying) return;
            isPlaying = true;
            
            if (audioCtx.state === 'suspended') {
                audioCtx.resume();
            }

            oscillator = audioCtx.createOscillator();
            let gainNode = audioCtx.createGain();
            
            oscillator.type = 'square';
            oscillator.frequency.setValueAtTime(800, audioCtx.currentTime);
            
            gainNode.gain.setValueAtTime(0.1, audioCtx.currentTime);
            gainNode.gain.exponentialRampToValueAtTime(0.5, audioCtx.currentTime + 0.1);
            
            oscillator.connect(gainNode);
            gainNode.connect(audioCtx.destination);
            
            const pulseRate = 8;
            const pulseOsc = audioCtx.createOscillator();
            const pulseGain = audioCtx.createGain();
            
            pulseOsc.type = 'sine';
            pulseOsc.frequency.setValueAtTime(pulseRate, audioCtx.currentTime);
            pulseOsc.connect(pulseGain.gain);
            gainNode.connect(pulseGain);
            pulseGain.connect(audioCtx.destination);
            
            pulseOsc.start();
            oscillator.start();
        }

        function stopAlarm() {
            if (!isPlaying) return;
            isPlaying = false;
            
            if (oscillator) {
                try {
                    oscillator.stop();
                    oscillator.disconnect();
                } catch(e) {}
                oscillator = null;
            }
        }

        function fetchStatus() {
            if (!isMonitoring) return;
            
            fetch('/status')
                .then(response => response.json())
                .then(data => {
                    const videoWrapper = document.getElementById('videoWrapper');
                    const drowsyCard = document.getElementById('drowsyCard');
                    const yawnCard = document.getElementById('yawnCard');
                    const tiltCard = document.getElementById('tiltCard');
                    const drowsyStatus = document.getElementById('drowsyStatus');
                    const yawnStatus = document.getElementById('yawnStatus');
                    const tiltStatus = document.getElementById('tiltStatus');
                    
                    document.getElementById('earValue').innerText = data.ear.toFixed(3);
                    document.getElementById('marValue').innerText = data.mar.toFixed(3);
                    document.getElementById('tiltValue').innerText = data.tilt_val.toFixed(1);

                    let alarming = false;

                    if (data.drowsy) {
                        drowsyCard.classList.add('danger');
                        drowsyStatus.innerText = 'Critical';
                        alarming = true;
                        if (!currentState.drowsy) { logEvent("Event: DROWSINESS detected."); currentState.drowsy = true; }
                    } else {
                        drowsyCard.classList.remove('danger');
                        drowsyStatus.innerText = 'Nominal';
                        if (currentState.drowsy) { logEvent("Event: Drowsiness cleared."); currentState.drowsy = false; }
                    }

                    if (data.yawn) {
                        yawnCard.classList.add('danger');
                        yawnStatus.innerText = 'Critical';
                        alarming = true;
                        if (!currentState.yawn) { logEvent("Event: YAWN detected."); currentState.yawn = true; }
                    } else {
                        yawnCard.classList.remove('danger');
                        yawnStatus.innerText = 'Nominal';
                        if (currentState.yawn) { logEvent("Event: Yawn cleared."); currentState.yawn = false; }
                    }

                    if (data.tilt) {
                        tiltCard.classList.add('danger');
                        tiltStatus.innerText = 'Critical';
                        alarming = true;
                        if (!currentState.tilt) { logEvent("Event: HEAD TILT detected."); currentState.tilt = true; }
                    } else {
                        tiltCard.classList.remove('danger');
                        tiltStatus.innerText = 'Nominal';
                        if (currentState.tilt) { logEvent("Event: Tilt cleared."); currentState.tilt = false; }
                    }

                    if (alarming) {
                        videoWrapper.classList.add('alert');
                        playAlarm();
                    } else {
                        videoWrapper.classList.remove('alert');
                        if (isPlaying) {
                            stopAlarm();
                        }
                    }
                })
                .catch(err => console.error("API error:", err));
        }
    </script>
</body>
</html>
"""

@app.route('/')
def index():
    return render_template_string(HTML_TEMPLATE)

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True, threaded=True)
