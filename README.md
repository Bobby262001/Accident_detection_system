# 🚨 AI-Powered Real-Time Accident Detection & Alert System

[![Python](https://img.shields.io/badge/Python-3.8%2B-blue.svg)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/Framework-Flask-red.svg)](https://flask.palletsprojects.com/)
[![Deep Learning](https://img.shields.io/badge/DL-TensorFlow%20%7C%20Keras-orange.svg)](https://tensorflow.org/)
[![Computer Vision](https://img.shields.io/badge/CV-YOLOv8-green.svg)](https://ultralytics.com/)
[![Tracker](https://img.shields.io/badge/Tracker-DeepSORT-lightgrey.svg)](https://github.com/nwojke/deep_sort)

An end-to-end intelligent traffic monitoring and accident detection system. This project utilizes state-of-the-art computer vision and deep learning techniques to detect traffic accidents, classify their severity in real-time, log incidents, and instantly dispatch SMS and email alerts with video clips to emergency contacts.

---

## 📸 System Architecture & Workflow

Here is how the accident detection pipeline processes frames and triggers alerts:

```mermaid
graph TD
    A[Video Source: Live / File] --> B[YOLOv8 COCO Detector]
    A --> C[YOLOv8 Accident Detector]
    B --> D[DeepSORT Object Tracking]
    C --> E{Accident Box Detected?}
    E -- No --> F[Continue Tracking]
    E -- Yes --> G[Extract 12-Frame Rolling Sequence]
    G --> H[ConvLSTM Sequence Classifier]
    H --> I[Determine Accident Type & Severity]
    I --> J{Severity Critical/High?}
    J -- No --> K[Log to DB & Dashboard]
    J -- Yes --> L[Trigger Alerting Engine]
    L --> M[Send Email with 3s Video Clip Attachment]
    L --> N[Send SMS via Twilio]
    L --> O[Emit SocketIO Real-Time Web Alert]
    L --> P[Log Incident to SQLite DB]
```

---

## 🚀 Key Features

*   **Real-Time Video Processing & Dashboard**: Stream video files or hook up live webcam feeds for real-time monitoring and processing.
*   **Multi-Object Tracking (MOT)**: Uses **YOLOv8** (COCO dataset classes: `person`, `car`, `motorcycle`, `bus`, `truck`) paired with **DeepSORT** to uniquely identify and track vehicles across frames.
*   **Accident Detection**: A customized **YOLOv8** model detects the spatial occurrence of crashes and collisions.
*   **Accident Classification & Severity Analysis**: A rolling 12-frame window is analyzed by a **ConvLSTM (Convolutional Long Short-Term Memory)** network to classify the accident type into one of 12 classes (e.g., `pedestrian_hit`, `head_on_collision`, `rollover`, `fire_or_explosions`, etc.) and determines the severity level (`Critical`, `High`, `Medium`, `Low`).
*   **Automated Alerting Engine**:
    *   **SMS Alerts**: Dispatched via **Twilio** containing details of the accident type, severity, tracked object ID, and time.
    *   **Email Alerts**: Sent via SMTP (configured for Gmail) with the **3-second accident video clip attached** (1.5 seconds pre-accident buffer + 1.5 seconds post-accident clip).
*   **Robust Web Interface**:
    *   Flask web server with **Flask-Login** user authentication (including Admin roles).
    *   **Flask-SocketIO** for real-time dashboard updates, live status streaming, and instant alert popups.
    *   Admin panels to manage users, monitor active sessions, and review historical alerts.
    *   Local SQLite database logging (`accident_detection.db`) for all session and alert histories.

---

## 🛠️ Technology Stack

*   **Backend**: Flask, Flask-SQLAlchemy, Flask-Login, Flask-SocketIO
*   **Deep Learning & CV**: TensorFlow/Keras (ConvLSTM), Ultralytics YOLOv8, DeepSORT (`deep-sort-realtime`), OpenCV
*   **API & Communication**: Twilio API (SMS), SMTP (Email alerts)
*   **Database**: SQLite

---

## 📂 Project Structure

```text
Accident_detection-main/
│
├── models/                           # Pre-trained models (YOLO & ConvLSTM)
│   ├── yolov8n.pt                    # standard COCO YOLOv8 nano model
│   ├── best.pt                       # YOLOv8 customized accident detection model
│   └── ConvLSTM_best_model.keras     # ConvLSTM accident category classifier
│
├── Train_Models/                     # Jupyter notebooks for model training/evaluation
│   ├── Yolo_Accident_thesis.ipynb
│   └── convlstm-03-fin.ipynb
│
├── Yolo_results/                     # YOLO training curves, metrics, and logs
│   ├── weights/                      # Model checkpoints
│   └── *.png, *.csv                  # F1, PR curves, Confusion Matrices
│
├── templates/                        # Flask HTML templates (Dashboard, Login, Alerts, etc.)
├── static/                           # CSS, JS, and image assets
├── uploads/                          # Temporary uploaded video files (ignored by git)
├── clips/                            # Generated accident video clips (ignored by git)
│
├── app.py                            # Flask Web application & SocketIO server
├── main.py                           # CLI entry point to run pipeline on local files
├── pipeline.py                       # Core video processing & inference pipeline
├── alerts.py                         # Email & SMS notification handlers
├── config.py                         # Configurations, path settings, and model loaders
├── utils.py                          # Video clipping and sequence extraction helper functions
├── requirements.txt                  # System dependencies
└── .env                              # Credentials (Twilio, Email app password) - (Keep secret!)
```

---

## ⚙️ Setup and Installation

### 1. Clone the Repository
```bash
git clone https://github.com/Bobby262001/Accident_detection_system.git
cd Accident_detection_system
```

### 2. Set Up Virtual Environment
It is recommended to use a virtual environment to manage dependencies:
```bash
python -m venv venv
# On Windows:
venv\Scripts\activate
# On macOS/Linux:
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

### 4. Configure Environment Variables
Create a file named `.env` in the root directory and add your credentials:
```ini
# Twilio Configuration
TWILIO_SID=your_twilio_sid_here
TWILIO_AUTH_TOKEN=your_twilio_auth_token_here
TWILIO_PHONE_NUMBER=your_twilio_phone_number_here
TO_PHONE_NUMBER=recipient_phone_number_here # e.g., +91XXXXXXXXXX

# Email Configuration (Gmail App Password)
FROM_EMAIL=your_email@gmail.com
EMAIL_APP_PASSWORD=your_gmail_app_password_here
ALERT_RECIPIENT_EMAIL=recipient_email@gmail.com
```
> ⚠️ **Important**: Never commit your `.env` file to version control. The repository has a `.gitignore` configured to keep your secrets safe.

### 5. Download Models
Ensure the following models are downloaded and placed inside the `models/` directory:
1.  `yolov8n.pt` (Downloaded automatically by Ultralytics on first run)
2.  Custom-trained YOLOv8 accident detector (`best.pt`)
3.  ConvLSTM classification model (`ConvLSTM_best_model.keras`)

---

## 🏃 Running the Application

### Option A: Run Pipeline via CLI
To process a video file directly from the command line:
1. Open `main.py` and set `video_input` to your video path (or set to `0` for live webcam detection).
2. Run:
```bash
python main.py
```

### Option B: Run Flask Web Dashboard
To launch the interactive Flask web interface:
1. Start the Flask application:
```bash
python app.py
```
2. Open your browser and navigate to: `http://127.0.0.1:5000`
3. Register a new user, log in, and use the dashboard to upload video files or run real-time detections.
