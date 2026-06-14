from flask import Flask, render_template, Response, jsonify, request, redirect, url_for, flash, session as flask_session
from flask_socketio import SocketIO, emit, disconnect
from flask_login import LoginManager, login_user, logout_user, login_required, current_user
from werkzeug.utils import secure_filename
import cv2
import threading
import queue
import json
import datetime as dt
from functools import wraps
from config import *
from alerts import *
from utils import *
from models import db, User, DetectionSession, Alert

app = Flask(__name__)
app.config['SECRET_KEY'] = 'accident-detection-secret-key-change-in-production'
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///accident_detection.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['MAX_CONTENT_LENGTH'] = 500 * 1024 * 1024  # 500MB max file size
ALLOWED_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv', 'flv', 'wmv', 'webm'}

db.init_app(app)
socketio = SocketIO(app, cors_allowed_origins="*")
login_manager = LoginManager()
login_manager.init_app(app)
login_manager.login_view = 'login'
login_manager.login_message = 'Please log in to access this page.'

# Create upload folder
os.makedirs(app.config['UPLOAD_FOLDER'], exist_ok=True)

@login_manager.user_loader
def load_user(user_id):
    return User.query.get(int(user_id))

# Admin required decorator
def admin_required(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not current_user.is_authenticated or not current_user.is_admin():
            flash('Admin access required.', 'error')
            return redirect(url_for('index'))
        return f(*args, **kwargs)
    return decorated_function

# Global state
class SystemState:
    def __init__(self):
        self.is_running = False
        self.video_source = None
        self.cap = None
        self.frame_queue = queue.Queue(maxsize=2)
        self.stats = {
            'total_frames': 0,
            'accidents_detected': 0,
            'alerts_sent': 0,
            'current_status': 'Idle',
            'fps': 0
        }
        self.recent_alerts = []
        self.lock = threading.Lock()
        self.current_session_id = None
        self.current_user_id = None

state = SystemState()

def process_video():
    """Background thread for video processing"""
    cap = state.cap
    if not cap or not cap.isOpened():
        return
    
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    
    # Process every Nth frame to speed up (skip frames)
    PROCESS_EVERY_N = 3  # process 1 in every 3 frames

    buffer_duration = 1.5
    frame_buffer = deque(maxlen=int(fps * buffer_duration))
    seq_buffer = deque(maxlen=12)   # rolling 12-frame buffer for ConvLSTM
    prediction_buffer = deque(maxlen=3)
    accident_saved_ids = set()
    accident_event_sent = False
    accident_free_counter = 0
    frame_idx = 0
    
    while state.is_running and cap.isOpened():
        success, frame = cap.read()
        if not success:
            break

        frame_idx += 1

        # Always keep rolling seq_buffer for ConvLSTM (resized copy)
        small = cv2.resize(frame, (64, 64))
        small = cv2.cvtColor(small, cv2.COLOR_BGR2RGB) / 255.0
        seq_buffer.append(small)

        # Skip heavy inference on non-sampled frames
        if frame_idx % PROCESS_EVERY_N != 0:
            frame_buffer.append(frame.copy())
            _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
            if not state.frame_queue.full():
                state.frame_queue.put(buffer.tobytes())
            continue
        
        # COCO detection
        coco_result = coco_model.predict(frame, imgsz=320, conf=0.4, verbose=False)[0]
        detections = []
        for box in coco_result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy()
            conf = box.conf[0].cpu().item()
            cls = int(box.cls[0].cpu().item())
            if cls in [0, 2, 3, 5, 7]:
                bbox = [x1, y1, x2 - x1, y2 - y1]
                detections.append((bbox, conf, cls))
        tracks = tracker.update_tracks(detections, frame=frame)
        
        # Accident detection
        acc_result = accident_model.predict(frame, imgsz=320, conf=0.4, verbose=False)[0]
        accident_detected = any(int(box.cls[0].cpu().item()) == 1 for box in acc_result.boxes)
        
        accident_type, severity, conf_val = None, None, 0
        
        # Draw accident boxes
        for box in acc_result.boxes:
            x1, y1, x2, y2 = box.xyxy[0].cpu().numpy().astype(int)
            cls_id = int(box.cls[0].cpu().item())
            conf_val = float(box.conf[0].cpu().item())
            label = "Accident" if cls_id == 1 else "Non-Accident"
            color = (0, 0, 255) if cls_id == 1 else (0, 255, 0)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            cv2.putText(frame, f"{label} {conf_val:.2f}", (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)
        
        # ConvLSTM prediction — use rolling seq_buffer, no extra VideoCapture
        if accident_detected and len(seq_buffer) == 12 and not accident_event_sent:
            seq = np.array(seq_buffer).reshape(1, 12, 64, 64, 3)
            pred = convlstm_model.predict(seq, verbose=0)
            accident_type = labels[np.argmax(pred)]
            severity = severity_levels.get(accident_type, "Unknown")
            prediction_buffer.append(accident_type)
            
            if len(prediction_buffer) == 3 and len(set(prediction_buffer)) == 1:
                if severity in ["High", "Critical"]:
                    for track in tracks:
                        if not track.is_confirmed() or track.track_id in accident_saved_ids:
                            continue
                        
                        class_name = "object"
                        if hasattr(track, "det_class") and track.det_class is not None:
                            try:
                                class_name = coco_classes[track.det_class]
                            except IndexError:
                                pass
                        
                        clip_path = save_fullframe_clip(
                            video_path=state.video_source,
                            pre_buffer_frames=list(frame_buffer),
                            start_frame_idx=frame_idx,
                            accident_type=accident_type,
                            fps=fps,
                            width=width,
                            height=height
                        )
                        
                        _accident_type = accident_type
                        _severity = severity
                        _class_name = class_name
                        _track_id = track.track_id

                        def alert_thread(at=_accident_type, sv=_severity, cn=_class_name, tid=_track_id, cp=clip_path):
                            if ALERTS_ENABLED:
                                send_email_alert(
                                    subject=f"🚨 {at} ({sv}) Detected",
                                    body=f"Accident Type: {at}\nSeverity: {sv}\nObject: {cn} (ID {tid})\nFrame: {frame_idx}",
                                    to_email=os.getenv("ALERT_RECIPIENT_EMAIL"),
                                    video_path=cp
                                )
                                send_sms_alert(tid, frame_idx, at, sv, cn)
                        
                        threading.Thread(target=alert_thread, daemon=True).start()
                        accident_saved_ids.add(track.track_id)
                        accident_event_sent = True
                        
                        # Save alert to database
                        if state.current_session_id:
                            try:
                                with app.app_context():
                                    alert = Alert(
                                        session_id=state.current_session_id,
                                        accident_type=accident_type,
                                        severity=severity,
                                        frame_number=frame_idx,
                                        track_id=track.track_id,
                                        object_type=class_name,
                                        clip_path=clip_path
                                    )
                                    db.session.add(alert)
                                    db.session.commit()
                            except Exception as e:
                                print(f"Error saving alert to database: {e}")
                        
                        with state.lock:
                            state.stats['accidents_detected'] += 1
                            state.stats['alerts_sent'] += 1
                            alert_data = {
                                'time': dt.datetime.now().astimezone().strftime('%Y-%m-%d %H:%M:%S'),
                                'type': accident_type,
                                'severity': severity,
                                'object': class_name,
                                'track_id': track.track_id,
                                'frame': frame_idx
                            }
                            state.recent_alerts.insert(0, alert_data)
                            if len(state.recent_alerts) > 10:
                                state.recent_alerts.pop()
                        
                        socketio.emit('new_alert', alert_data, room=f'user_{state.current_user_id}')
        
        # Draw tracks
        for track in tracks:
            if not track.is_confirmed():
                continue
            l, t, r, b = map(int, track.to_ltrb())
            class_name = "object"
            if hasattr(track, "det_class") and track.det_class is not None:
                try:
                    class_name = coco_classes[track.det_class]
                except IndexError:
                    pass
            label = f"ID {track.track_id} - {class_name}"
            cv2.rectangle(frame, (l, t), (r, b), (0, 255, 0), 2)
            cv2.putText(frame, label, (l, t - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        
        # Status text
        status_text = "No Accident" if not accident_detected else f"Accident - {accident_type} ({severity})"
        status_color = (0, 255, 0) if not accident_detected else (0, 0, 255)
        cv2.putText(frame, status_text, (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1.2, status_color, 3)
        
        # Update accident-free counter
        if accident_detected:
            accident_free_counter = 0
        else:
            accident_free_counter += 1
            if accident_free_counter > 100:
                accident_event_sent = False
        
        frame_buffer.append(frame.copy())
        
        with state.lock:
            state.stats['total_frames'] = frame_idx
            state.stats['current_status'] = status_text
            state.stats['fps'] = fps
        
        _, buffer = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if not state.frame_queue.full():
            state.frame_queue.put(buffer.tobytes())
    
    cap.release()
    state.is_running = False
    # Clear alerts when video finishes naturally
    with state.lock:
        state.recent_alerts = []
        state.stats = {
            'total_frames': 0,
            'accidents_detected': 0,
            'alerts_sent': 0,
            'current_status': 'Idle',
            'fps': 0
        }

def generate_frames():
    """Generator for video streaming"""
    while True:
        try:
            frame = state.frame_queue.get(timeout=1)
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
        except queue.Empty:
            if not state.is_running:
                break

@app.route('/')
def landing():
    if current_user.is_authenticated:
        if current_user.is_admin():
            return redirect(url_for('admin_dashboard'))
        else:
            return redirect(url_for('index'))
    return render_template('landing.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if current_user.is_authenticated:
        return redirect(url_for('index'))
    
    if request.method == 'POST':
        data = request.json
        username = data.get('username')
        password = data.get('password')
        
        user = User.query.filter_by(username=username).first()
        
        if user and user.check_password(password):
            if not user.is_active:
                return jsonify({'status': 'error', 'message': 'Account is disabled'})
            
            login_user(user)
            user.last_login = dt.datetime.now()
            db.session.commit()

            # Reset in-memory state for the new user session
            with state.lock:
                state.recent_alerts = []
                state.stats = {
                    'total_frames': 0,
                    'accidents_detected': 0,
                    'alerts_sent': 0,
                    'current_status': 'Idle',
                    'fps': 0
                }
            
            return jsonify({
                'status': 'success',
                'message': 'Login successful',
                'role': user.role,
                'redirect': url_for('admin_dashboard') if user.is_admin() else url_for('index')
            })
        else:
            return jsonify({'status': 'error', 'message': 'Invalid username or password'})
    
    return render_template('login.html')

@app.route('/register', methods=['GET', 'POST'])
def register():
    if current_user.is_authenticated:
        return redirect(url_for('index'))
    
    if request.method == 'POST':
        data = request.json
        username = data.get('username')
        email = data.get('email')
        password = data.get('password')
        
        if User.query.filter_by(username=username).first():
            return jsonify({'status': 'error', 'message': 'Username already exists'})
        
        if User.query.filter_by(email=email).first():
            return jsonify({'status': 'error', 'message': 'Email already registered'})
        
        user = User(username=username, email=email, role='user')
        user.set_password(password)
        db.session.add(user)
        db.session.commit()
        
        return jsonify({'status': 'success', 'message': 'Registration successful'})
    
    return render_template('register.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('landing'))

@app.route('/dashboard')
@login_required
def index():
    return render_template('index.html', user=current_user)

@app.route('/video_feed')
@login_required
def video_feed():
    return Response(generate_frames(), mimetype='multipart/x-mixed-replace; boundary=frame')

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

@app.route('/upload', methods=['POST'])
@login_required
def upload_file():
    if 'video' not in request.files:
        return jsonify({'status': 'error', 'message': 'No file provided'})
    
    file = request.files['video']
    if file.filename == '':
        return jsonify({'status': 'error', 'message': 'No file selected'})
    
    if not allowed_file(file.filename):
        return jsonify({'status': 'error', 'message': 'Invalid file type. Allowed: mp4, avi, mov, mkv, flv, wmv, webm'})
    
    filename = secure_filename(file.filename)
    timestamp = dt.datetime.now().strftime('%Y%m%d_%H%M%S')
    filename = f"{timestamp}_{filename}"
    filepath = os.path.join(app.config['UPLOAD_FOLDER'], filename)
    
    try:
        file.save(filepath)
        return jsonify({'status': 'success', 'message': 'File uploaded successfully', 'filepath': filepath})
    except Exception as e:
        return jsonify({'status': 'error', 'message': f'Upload failed: {str(e)}'})

@app.route('/start', methods=['POST'])
@login_required
def start_detection():
    if state.is_running:
        return jsonify({'status': 'error', 'message': 'Already running'})
    
    data = request.json
    source = data.get('source', 0)
    
    # Handle webcam (0) or video file path
    if source == 'webcam':
        source = 0
    
    state.video_source = source
    state.cap = cv2.VideoCapture(source)
    
    if not state.cap.isOpened():
        return jsonify({'status': 'error', 'message': 'Failed to open video source'})
    
    # Create detection session
    session = DetectionSession(
        user_id=current_user.id,
        video_source=str(source)
    )
    db.session.add(session)
    db.session.commit()
    
    state.current_session_id = session.id
    state.current_user_id = current_user.id
    state.is_running = True
    threading.Thread(target=process_video, daemon=True).start()
    
    return jsonify({'status': 'success', 'message': 'Detection started'})

@app.route('/stop', methods=['POST'])
@login_required
def stop_detection():
    state.is_running = False
    if state.cap:
        state.cap.release()
    
    # Update session end time and stats
    if state.current_session_id:
        try:
            session = DetectionSession.query.get(state.current_session_id)
            if session:
                session.end_time = dt.datetime.now()
                session.total_frames = state.stats['total_frames']
                session.accidents_detected = state.stats['accidents_detected']
                session.alerts_sent = state.stats['alerts_sent']
                db.session.commit()
        except Exception as e:
            print(f"Error updating session: {e}")
        finally:
            state.current_session_id = None
    
    # Clear in-memory alerts and stats for next run
    with state.lock:
        state.recent_alerts = []
        state.stats = {
            'total_frames': 0,
            'accidents_detected': 0,
            'alerts_sent': 0,
            'current_status': 'Idle',
            'fps': 0
        }
    
    return jsonify({'status': 'success', 'message': 'Detection stopped'})

@app.route('/running_status')
@login_required
def running_status():
    return jsonify({'is_running': state.is_running})

@app.route('/stats')
@login_required
def get_stats():
    # Only return live stats if the current user owns the running session
    if state.is_running and state.current_user_id == current_user.id:
        with state.lock:
            return jsonify(state.stats)
    # Otherwise return stats from DB for this user's last session
    last_session = DetectionSession.query.filter_by(user_id=current_user.id)\
        .order_by(DetectionSession.start_time.desc()).first()
    if last_session:
        return jsonify({
            'total_frames': last_session.total_frames,
            'accidents_detected': last_session.accidents_detected,
            'alerts_sent': last_session.alerts_sent,
            'current_status': 'Idle',
            'fps': 0
        })
    return jsonify({'total_frames': 0, 'accidents_detected': 0, 'alerts_sent': 0, 'current_status': 'Idle', 'fps': 0})

@app.route('/alerts')
@login_required
def get_alerts():
    # Fetch alerts only from this user's sessions
    user_session_ids = [s.id for s in DetectionSession.query.filter_by(user_id=current_user.id).all()]
    if not user_session_ids:
        return jsonify([])
    alerts = Alert.query.filter(Alert.session_id.in_(user_session_ids))\
        .order_by(Alert.timestamp.desc()).limit(10).all()
    return jsonify([a.to_dict() for a in alerts])

@app.route('/uploaded_videos')
@login_required
def get_uploaded_videos():
    try:
        files = os.listdir(app.config['UPLOAD_FOLDER'])
        videos = [f for f in files if allowed_file(f)]
        videos.sort(reverse=True)  # Most recent first
        return jsonify({'status': 'success', 'videos': videos})
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)})

@socketio.on('connect')
def handle_connect():
    if not current_user.is_authenticated:
        disconnect()
        return False
    from flask_socketio import join_room
    join_room(f'user_{current_user.id}')
    emit('connection_response', {'status': 'connected'})

# Admin routes
@app.route('/admin')
@login_required
@admin_required
def admin_dashboard():
    total_users = User.query.count()
    total_sessions = DetectionSession.query.count()
    total_alerts = Alert.query.count()
    recent_sessions = DetectionSession.query.order_by(DetectionSession.start_time.desc()).limit(10).all()
    
    return render_template('admin_dashboard.html', 
                         total_users=total_users,
                         total_sessions=total_sessions,
                         total_alerts=total_alerts,
                         recent_sessions=recent_sessions)

@app.route('/admin/users')
@login_required
@admin_required
def admin_users():
    users = User.query.all()
    return render_template('admin_users.html', users=users)

@app.route('/admin/user/<int:user_id>/toggle', methods=['POST'])
@login_required
@admin_required
def toggle_user(user_id):
    user = User.query.get_or_404(user_id)
    if user.id == current_user.id:
        return jsonify({'status': 'error', 'message': 'Cannot disable your own account'})
    
    user.is_active = not user.is_active
    db.session.commit()
    return jsonify({'status': 'success', 'message': f'User {"enabled" if user.is_active else "disabled"}'})

@app.route('/admin/user/<int:user_id>/delete', methods=['POST'])
@login_required
@admin_required
def delete_user(user_id):
    user = User.query.get_or_404(user_id)
    if user.id == current_user.id:
        return jsonify({'status': 'error', 'message': 'Cannot delete your own account'})
    
    db.session.delete(user)
    db.session.commit()
    return jsonify({'status': 'success', 'message': 'User deleted'})

@app.route('/admin/sessions')
@login_required
@admin_required
def admin_sessions():
    sessions = DetectionSession.query.order_by(DetectionSession.start_time.desc()).all()
    return render_template('admin_sessions.html', sessions=sessions)

@app.route('/admin/alerts')
@login_required
@admin_required
def admin_alerts():
    alerts = Alert.query.order_by(Alert.timestamp.desc()).limit(100).all()
    return render_template('admin_alerts.html', alerts=alerts)

if __name__ == '__main__':
    with app.app_context():
        db.create_all()
        # Fix orphaned sessions from previous runs
        orphaned = DetectionSession.query.filter_by(end_time=None).all()
        for s in orphaned:
            s.end_time = s.start_time
        if orphaned:
            db.session.commit()
            print(f'Fixed {len(orphaned)} orphaned session(s)')
        # Create default admin if not exists
        if not User.query.filter_by(username='admin').first():
            admin = User(username='admin', email='admin@accident-detection.com', role='admin')
            admin.set_password('admin123')
            db.session.add(admin)
            db.session.commit()
            print('Default admin created: username=admin, password=admin123')
    
    socketio.run(app, host='0.0.0.0', port=5000, debug=True)
