from flask_sqlalchemy import SQLAlchemy
from flask_login import UserMixin
from werkzeug.security import generate_password_hash, check_password_hash
import datetime

db = SQLAlchemy()

class User(UserMixin, db.Model):
    __tablename__ = 'users'
    
    id = db.Column(db.Integer, primary_key=True)
    username = db.Column(db.String(80), unique=True, nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=False)
    password_hash = db.Column(db.String(255), nullable=False)
    role = db.Column(db.String(20), default='user')  # 'admin' or 'user'
    is_active = db.Column(db.Boolean, default=True)
    created_at = db.Column(db.DateTime, default=datetime.datetime.now)
    last_login = db.Column(db.DateTime)
    
    # Relationships
    sessions = db.relationship('DetectionSession', backref='user', lazy=True)
    
    def set_password(self, password):
        self.password_hash = generate_password_hash(password)
    
    def check_password(self, password):
        return check_password_hash(self.password_hash, password)
    
    def is_admin(self):
        return self.role == 'admin'
    
    def __repr__(self):
        return f'<User {self.username}>'

class DetectionSession(db.Model):
    __tablename__ = 'detection_sessions'
    
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    video_source = db.Column(db.String(255))
    start_time = db.Column(db.DateTime, default=datetime.datetime.now)
    end_time = db.Column(db.DateTime)
    total_frames = db.Column(db.Integer, default=0)
    accidents_detected = db.Column(db.Integer, default=0)
    alerts_sent = db.Column(db.Integer, default=0)
    
    def __repr__(self):
        return f'<Session {self.id} by User {self.user_id}>'

class Alert(db.Model):
    __tablename__ = 'alerts'
    
    id = db.Column(db.Integer, primary_key=True)
    session_id = db.Column(db.Integer, db.ForeignKey('detection_sessions.id'))
    accident_type = db.Column(db.String(100))
    severity = db.Column(db.String(20))
    frame_number = db.Column(db.Integer)
    track_id = db.Column(db.Integer)
    object_type = db.Column(db.String(50))
    clip_path = db.Column(db.String(255))
    timestamp = db.Column(db.DateTime, default=datetime.datetime.now)
    
    def to_dict(self):
        return {
            'id': self.id,
            'time': self.timestamp.strftime('%Y-%m-%d %H:%M:%S') if self.timestamp else '',
            'type': self.accident_type,
            'severity': self.severity,
            'object': self.object_type,
            'track_id': self.track_id,
            'frame': self.frame_number
        }
    
    def __repr__(self):
        return f'<Alert {self.id} - {self.accident_type}>'
