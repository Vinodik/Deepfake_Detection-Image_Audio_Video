# 🛡️ Sentient Shield: Multi-Modal Deepfake Detection Forensics Platform

[![Python](https://img.shields.io/badge/Python-3.9%2B-blue.svg)](https://www.python.org/)
[![Framework](https://img.shields.io/badge/Framework-Flask%203.x-lightgrey.svg)](https://palletsprojects.com/p/flask/)
[![AI Engine](https://img.shields.io/badge/AI%20Engine-Google%20Gemini%20Multimodal-blueviolet.svg)](https://ai.google.dev/)
[![Database](https://img.shields.io/badge/Database-SQLite3%20(multiD.db)-emerald.svg)](https://www.sqlite.org/)
[![UI Style](https://img.shields.io/badge/Design-Cyber%20Forensics%20Dark%20Glass-00f2fe.svg)](#)

A state-of-the-art **Multi-Modal Deepfake Forensics Platform** designed to analyze and detect synthetic manipulations across **Images, Audio clips, and Video streams**. 

The platform combines **Google Gemini Multimodal AI** vision and acoustic intelligence with classical digital signal processing: **16-Orientation Gabor Filter Banks**, **2D Fast Fourier Transform (FFT) Power Spectrum**, **Error Level Analysis (ELA)**, **Short-Time Fourier Transform (STFT)**, and **Temporal Keyframe Biometric Consistency Curves**.

---

## ⚡ Quick Start: Running with Terminal Commands

### 1. Prerequisites
Ensure you have **Python 3.9 or higher** and **pip** installed.  
Verify in your terminal:
```bash
python --version
pip --version
```
*(Optional but recommended)* Verify FFmpeg is installed if processing custom video/audio formats:
```bash
ffmpeg -version
```

---

### 2. Navigate to Project Directory
Open your terminal (PowerShell, Command Prompt, or Bash) and navigate to the project root:

```bash
cd "c:\Users\vinod\Downloads\Deepfake_Detection-Image_Audio_Video-main"
```

---

### 3. (Recommended) Create & Activate a Virtual Environment

**On Windows (PowerShell):**
```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
```

**On Windows (Command Prompt `cmd`):**
```cmd
python -m venv venv
venv\Scripts\activate.bat
```

**On Linux / macOS:**
```bash
python3 -m venv venv
source venv/bin/activate
```

---

### 4. Install Dependencies
Install all required libraries via terminal:

```bash
pip install flask werkzeug requests opencv-python numpy scipy
```

*(Optional: For legacy desktop modules, you may also install `pyqt5 librosa matplotlib easygui`)*.

---

### 5. Configure Gemini API Key *(Optional)*
The application is pre-configured with a default working API key in `gemini_detector.py`.  
To supply your own custom Google Gemini API Key via terminal environment variables:

**PowerShell:**
```powershell
$env:GEMINI_API_KEY="YOUR_GEMINI_API_KEY_HERE"
```

**Command Prompt (`cmd`):**
```cmd
set GEMINI_API_KEY=YOUR_GEMINI_API_KEY_HERE
```

**Linux / macOS:**
```bash
export GEMINI_API_KEY="YOUR_GEMINI_API_KEY_HERE"
```

---

### 6. Launch the Application

**Option A: Run Directly with Python (Recommended)**
```bash
python app.py
```

**Option B: Using the Windows Batch Launcher**
```cmd
.\run_web.bat
```

Once launched, you will see the terminal output:
```text
Starting Multi-Modal Deepfake Detection Web Application on port 5000...
 * Serving Flask app 'app'
 * Running on http://127.0.0.1:5000
```

---

### 7. Access the Web Dashboard
Open your web browser and navigate to:
👉 **[http://127.0.0.1:5000](http://127.0.0.1:5000)**

#### 🔑 Default Login Credentials:
- **Username**: `admin`
- **Password**: `admin`

*(You can also register a new account on the `/signup` page, or update credentials in the Analyst Profile).*

---

## 🛠️ Testing via REST API (Terminal cURL)

You can run automated forensic inspections directly from your terminal using `curl`:

### Inspect an Image:
```bash
curl -X POST http://127.0.0.1:5000/api/detect/image \
  -F "file=@path/to/test_image.jpg" \
  -b "session=YOUR_SESSION_COOKIE"
```

### Quick Preset Sample Test:
```bash
curl -X POST http://127.0.0.1:5000/api/detect/image \
  -d "is_sample=true" \
  -d "sample_name=sample_deepfake_image.jpg"
```

### Inspect an Audio File:
```bash
curl -X POST http://127.0.0.1:5000/api/detect/audio \
  -F "file=@path/to/test_audio.wav"
```

### Inspect a Video File:
```bash
curl -X POST http://127.0.0.1:5000/api/detect/video \
  -F "file=@path/to/test_video.mp4"
```

---

## 🏛️ Architecture & Forensic Modalities

```
                        +---------------------------------------+
                        |   Sentient Shield Forensic Engine     |
                        +---------------------------------------+
                                            |
        +-----------------------------------+-----------------------------------+
        |                                   |                                   |
        v                                   v                                   v
 [📷 IMAGE FORENSICS]              [🔊 AUDIO FORENSICS]                [🎥 VIDEO FORENSICS]
 • Google Gemini Vision             • Google Gemini Audio               • Google Gemini Keyframe Seq
 • 16-Dir Gabor Filter Bank         • 16kHz Mono Normalization          • Temporal Continuity Scoring
 • 2D FFT Lattice Analysis          • STFT Spectrogram Matrix           • Frame-to-frame Warping Risk
 • Error Level Analysis (ELA)       • Pitch Jitter Micro-tremor         • Flagged Frame Bounding HUD
```

### 1. Image Forensics
- **Google Gemini Multimodal Vision**: Detects diffusion/GAN artifacts, pupil and anatomical asymmetry, and synthetic blending boundaries.
- **Gabor Filter Heatmap**: 16 radial orientations ($0$ to $\pi$) capturing texture irregularities.
- **2D FFT Power Spectrum**: Visualizes high-frequency spikes and lattice grids typical of generative upsamplers.
- **Error Level Analysis (ELA)**: Resaves at 90% quality and computes pixel delta matrices to highlight localized splicing.

### 2. Audio Forensics
- **Google Gemini Multimodal Audio**: Distinguishes organic vocal cord vibrations and breathing cadence from TTS and cloned voices (ElevenLabs, Tortoise, RVC).
- **Interactive Acoustic Waveform**: Normalized amplitude envelope.
- **STFT Spectrogram Matrix**: Highlights high-frequency vocoder buzz, periodic smearing, and phase distortion.

### 3. Video Forensics
- **Chronological Keyframe Sequence**: Samples 4 evenly distributed keyframes across the timeline.
- **Temporal Consistency Curve**: Visualizes frame-to-frame stability and flags anomalous facial warping.
- **Per-Frame Risk Score**: Inspects isolated frames with individual risk ratings.

---

## 📂 Directory Layout

```text
Deepfake_Detection-Image_Audio_Video-main/
│
├── app.py                      # Flask Application Controller & API Endpoints
├── gemini_detector.py          # Google Gemini Multimodal Forensic Core & Visualizers
├── detectors.py                # Classical DSP & Local Feature Extractors
├── database.py                 # SQLite Multi-modal Database Layer (multiD.db)
├── run_web.bat                 # 1-Click Windows Terminal Launcher
│
├── data/
│   └── multiD.db               # SQLite Database (userdetails, profiles, scan_history)
│
├── static/
│   ├── css/style.css           # Dark Cyber-Forensics Glassmorphism Design System
│   ├── js/main.js              # Client-side Scanning Telemetry & Waveform Visualizers
│   └── samples/                # Built-in Preset Test Media (Images, Audio, Video)
│
├── templates/
│   ├── base.html               # Master Layout with Navigation & Live Engine Pill
│   ├── detect.html             # Multi-Modal Detection Studio & Evidence Viewer
│   ├── dashboard.html          # Forensic Analytics & Metrics Dashboard
│   ├── history.html            # Scan Audit Logs with Delete & Clear Modal
│   ├── profile.html            # Analyst Profile & Security Settings
│   ├── login.html              # Secure Authentication Portal
│   ├── signup.html             # Analyst Registration
│   └── about.html              # Mathematical & Architectural Specifications
│
└── README.md                   # This Documentation
```

---

## 🛡️ Database Management

The platform automatically maintains a relational SQLite database at `data/multiD.db`.

### Resetting / Inspecting via Terminal:
```bash
python -c "import sqlite3; conn = sqlite3.connect('data/multiD.db'); c = conn.cursor(); c.execute('SELECT username, media_type, verdict, confidence, created_at FROM scan_history ORDER BY id DESC LIMIT 5'); print(c.fetchall())"
```

---

## 👨‍💻 Legacy Desktop GUI (PyQt5)

If you wish to run the legacy PyQt5 desktop GUI application:

```bash
cd "Deepfake_Detection-Image_Audio_Video-main/BE Project DFD/Deepfake Detection"
python login.py
```

---

## 📄 License & Attribution

Developed for advanced multi-modal digital media forensics, cyber-intelligence, and synthetic media authentication.
All detections powered by Google Gemini Multimodal AI.
