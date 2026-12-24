import os
import time
from flask import Flask, render_template, request, redirect, url_for, session, jsonify, flash, send_from_directory
from werkzeug.utils import secure_filename
import database as db
import detectors as dt
import gemini_detector as gemini_dt

app = Flask(__name__)
app.secret_key = 'sentient-shield-deepfake-detection-secret-key-2026'

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(BASE_DIR, 'uploads')
SAMPLES_DIR = os.path.join(BASE_DIR, 'static', 'samples')
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(SAMPLES_DIR, exist_ok=True)

ALLOWED_IMAGE_EXTS = {'jpg', 'jpeg', 'png', 'webp', 'bmp', 'tiff'}
ALLOWED_AUDIO_EXTS = {'wav', 'mp3', 'ogg', 'flac', 'm4a', 'aac'}
ALLOWED_VIDEO_EXTS = {'mp4', 'webm', 'avi', 'mov', 'mkv', 'flv'}

# Ensure database is initialized
db.init_db()

def format_file_size(size_bytes):
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024 * 1024:
        return f"{round(size_bytes / 1024, 1)} KB"
    else:
        return f"{round(size_bytes / (1024 * 1024), 2)} MB"

def get_current_user():
    if 'username' in session:
        return db.get_user_profile(session['username'])
    return None

def login_required(func):
    from functools import wraps
    @wraps(func)
    def decorated_view(*args, **kwargs):
        if 'username' not in session:
            flash("Please sign in to access the forensic workstation.", "warning")
            return redirect(url_for('login', next=request.path))
        return func(*args, **kwargs)
    return decorated_view

@app.context_processor
def inject_user():
    return {'current_user': get_current_user()}

# ----------------- Authentication Routes -----------------

@app.route('/')
def index():
    if 'username' in session:
        return redirect(url_for('dashboard'))
    return redirect(url_for('login'))

@app.route('/login', methods=['GET', 'POST'])
def login():
    if 'username' in session:
        return redirect(url_for('dashboard'))

    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '').strip()

        if not username or not password:
            flash("Please enter both username and password.", "danger")
            return render_template('login.html')

        user = db.verify_user(username, password)
        if user:
            session['username'] = user['username']
            session['email'] = user['email']
            flash(f"Welcome back, Investigator {user['username']}!", "success")
            next_url = request.args.get('next') or url_for('dashboard')
            return redirect(next_url)
        else:
            flash("Invalid credentials. Please verify username and password.", "danger")

    return render_template('login.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if 'username' in session:
        return redirect(url_for('dashboard'))

    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        email = request.form.get('email', '').strip()
        mob = request.form.get('mob', '').strip()
        full_name = request.form.get('full_name', '').strip()
        password = request.form.get('password', '').strip()
        confirm_password = request.form.get('confirm_password', '').strip()

        if not all([username, email, mob, password]):
            flash("All required fields must be filled.", "danger")
            return render_template('signup.html')

        if '@' not in email:
            flash("Please provide a valid email address.", "danger")
            return render_template('signup.html')

        if password != confirm_password:
            flash("Passwords do not match.", "danger")
            return render_template('signup.html')

        success, msg = db.register_user(username, email, mob, password, full_name)
        if success:
            flash("Account registered successfully! You can now log in.", "success")
            return redirect(url_for('login'))
        else:
            flash(msg, "danger")

    return render_template('signup.html')

@app.route('/logout')
def logout():
    session.clear()
    flash("Session terminated securely.", "info")
    return redirect(url_for('login'))

# ----------------- Dashboard & Workspace -----------------

@app.route('/dashboard')
@login_required
def dashboard():
    username = session['username']
    stats = db.get_dashboard_stats(username)
    return render_template('dashboard.html', stats=stats)

@app.route('/detect')
@login_required
def detect():
    modality = request.args.get('mode', 'image')
    return render_template('detect.html', initial_mode=modality)

@app.route('/history')
@login_required
def history():
    username = session['username']
    mode_filter = request.args.get('mode', 'all')
    verdict_filter = request.args.get('verdict', 'all')
    scans = db.get_scan_history(username, mode_filter, verdict_filter, limit=100)
    return render_template('history.html', scans=scans, current_mode=mode_filter, current_verdict=verdict_filter)

@app.route('/profile')
@login_required
def profile():
    user = get_current_user()
    stats = db.get_dashboard_stats(session['username'])
    return render_template('profile.html', user=user, stats=stats)

@app.route('/about')
def about():
    return render_template('about.html')

# ----------------- Detection REST APIs -----------------

@app.route('/api/detect/image', methods=['POST'])
@login_required
def api_detect_image():
    try:
        username = session['username']
        is_sample = request.form.get('is_sample') == 'true'
        sample_name = request.form.get('sample_name')

        if is_sample and sample_name:
            file_path = os.path.join(SAMPLES_DIR, secure_filename(sample_name))
            if not os.path.exists(file_path):
                return jsonify({'success': False, 'error': 'Sample file not found.'}), 404
            with open(file_path, 'rb') as f:
                img_bytes = f.read()
            filename = sample_name
            file_size_str = format_file_size(len(img_bytes))
        else:
            if 'file' not in request.files:
                return jsonify({'success': False, 'error': 'No file provided.'}), 400
            file = request.files['file']
            if file.filename == '':
                return jsonify({'success': False, 'error': 'No file selected.'}), 400
            ext = file.filename.rsplit('.', 1)[-1].lower() if '.' in file.filename else ''
            if ext not in ALLOWED_IMAGE_EXTS:
                return jsonify({'success': False, 'error': f'Unsupported image format: .{ext}'}), 400

            img_bytes = file.read()
            filename = secure_filename(file.filename)
            file_size_str = format_file_size(len(img_bytes))

        # Perform forensic analysis via Google Gemini Multimodal Vision
        t0 = time.time()
        try:
            analysis = gemini_dt.detect_image_gemini(img_bytes)
        except Exception as e:
            print(f"[Gemini Fallback] Image detection error: {e}")
            analysis = dt.analyze_image(img_bytes)
        elapsed = round(time.time() - t0, 3)

        # Log to database
        scan_id = db.add_scan_history(
            username=username,
            media_type='image',
            filename=filename,
            file_size=file_size_str,
            verdict=analysis['verdict'],
            confidence=analysis['confidence'],
            metrics=analysis['metrics'],
            thumbnail_url=analysis['visuals'].get('original_hud', '')
        )

        return jsonify({
            'success': True,
            'scan_id': scan_id,
            'filename': filename,
            'file_size': file_size_str,
            'media_type': 'image',
            'verdict': analysis['verdict'],
            'confidence': analysis['confidence'],
            'metrics': analysis['metrics'],
            'visuals': analysis['visuals'],
            'processing_time': elapsed
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/detect/audio', methods=['POST'])
@login_required
def api_detect_audio():
    try:
        username = session['username']
        is_sample = request.form.get('is_sample') == 'true'
        sample_name = request.form.get('sample_name')

        if is_sample and sample_name:
            file_path = os.path.join(SAMPLES_DIR, secure_filename(sample_name))
            if not os.path.exists(file_path):
                return jsonify({'success': False, 'error': 'Sample audio not found.'}), 404
            with open(file_path, 'rb') as f:
                aud_bytes = f.read()
            filename = sample_name
            file_size_str = format_file_size(len(aud_bytes))
        else:
            if 'file' not in request.files:
                return jsonify({'success': False, 'error': 'No audio file provided.'}), 400
            file = request.files['file']
            if file.filename == '':
                return jsonify({'success': False, 'error': 'No file selected.'}), 400
            ext = file.filename.rsplit('.', 1)[-1].lower() if '.' in file.filename else ''
            if ext not in ALLOWED_AUDIO_EXTS:
                return jsonify({'success': False, 'error': f'Unsupported audio format: .{ext}'}), 400

            aud_bytes = file.read()
            filename = secure_filename(file.filename)
            file_size_str = format_file_size(len(aud_bytes))

        # Perform acoustic analysis via Google Gemini Multimodal Audio
        t0 = time.time()
        try:
            analysis = gemini_dt.detect_audio_gemini(aud_bytes, filename=filename)
        except Exception as e:
            print(f"[Gemini Fallback] Audio detection error: {e}")
            analysis = dt.analyze_audio(aud_bytes, filename=filename)
        elapsed = round(time.time() - t0, 3)

        # Log to database
        scan_id = db.add_scan_history(
            username=username,
            media_type='audio',
            filename=filename,
            file_size=file_size_str,
            verdict=analysis['verdict'],
            confidence=analysis['confidence'],
            metrics=analysis['metrics'],
            thumbnail_url=analysis.get('spectrogram_url', '')
        )

        return jsonify({
            'success': True,
            'scan_id': scan_id,
            'filename': filename,
            'file_size': file_size_str,
            'media_type': 'audio',
            'verdict': analysis['verdict'],
            'confidence': analysis['confidence'],
            'metrics': analysis['metrics'],
            'waveform': analysis['waveform'],
            'spectrogram_url': analysis['spectrogram_url'],
            'processing_time': elapsed
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

@app.route('/api/detect/video', methods=['POST'])
@login_required
def api_detect_video():
    try:
        username = session['username']
        is_sample = request.form.get('is_sample') == 'true'
        sample_name = request.form.get('sample_name')

        if is_sample and sample_name:
            file_path = os.path.join(SAMPLES_DIR, secure_filename(sample_name))
            if not os.path.exists(file_path):
                return jsonify({'success': False, 'error': 'Sample video not found.'}), 404
            with open(file_path, 'rb') as f:
                vdo_bytes = f.read()
            filename = sample_name
            file_size_str = format_file_size(len(vdo_bytes))
        else:
            if 'file' not in request.files:
                return jsonify({'success': False, 'error': 'No video file provided.'}), 400
            file = request.files['file']
            if file.filename == '':
                return jsonify({'success': False, 'error': 'No file selected.'}), 400
            ext = file.filename.rsplit('.', 1)[-1].lower() if '.' in file.filename else ''
            if ext not in ALLOWED_VIDEO_EXTS:
                return jsonify({'success': False, 'error': f'Unsupported video format: .{ext}'}), 400

            vdo_bytes = file.read()
            filename = secure_filename(file.filename)
            file_size_str = format_file_size(len(vdo_bytes))

        # Perform temporal video analysis via Google Gemini Multimodal Keyframes
        t0 = time.time()
        try:
            analysis = gemini_dt.detect_video_gemini(vdo_bytes, filename=filename)
        except Exception as e:
            print(f"[Gemini Fallback] Video detection error: {e}")
            analysis = dt.analyze_video(vdo_bytes, filename=filename)
        elapsed = round(time.time() - t0, 3)

        # Get first thumbnail if available
        first_thumb = ""
        if analysis.get('flagged_frames'):
            first_thumb = analysis['flagged_frames'][0].get('thumbnail', '')

        # Log to database
        scan_id = db.add_scan_history(
            username=username,
            media_type='video',
            filename=filename,
            file_size=file_size_str,
            verdict=analysis['verdict'],
            confidence=analysis['confidence'],
            metrics=analysis['metrics'],
            thumbnail_url=first_thumb
        )

        return jsonify({
            'success': True,
            'scan_id': scan_id,
            'filename': filename,
            'file_size': file_size_str,
            'media_type': 'video',
            'verdict': analysis['verdict'],
            'confidence': analysis['confidence'],
            'metrics': analysis['metrics'],
            'timeline': analysis['timeline'],
            'flagged_frames': analysis['flagged_frames'],
            'processing_time': elapsed
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

# ----------------- User Profile & History APIs -----------------

@app.route('/api/profile/update', methods=['POST'])
@login_required
def api_update_profile():
    username = session['username']
    full_name = request.form.get('full_name', '').strip()
    email = request.form.get('email', '').strip()
    mob = request.form.get('mob', '').strip()
    bio = request.form.get('bio', '').strip()
    avatar = request.form.get('avatar', 'avatar-1.png').strip()

    if not email or '@' not in email:
        return jsonify({'success': False, 'error': 'Please enter a valid email.'}), 400

    cleaned_mob = "".join(filter(str.isdigit, mob))
    if len(cleaned_mob) != 10:
        return jsonify({'success': False, 'error': 'Mobile number must be exactly 10 digits.'}), 400

    db.update_user_profile(username, full_name, email, cleaned_mob, bio, avatar)
    session['email'] = email
    return jsonify({'success': True, 'message': 'Profile updated successfully.'})

@app.route('/api/profile/password', methods=['POST'])
@login_required
def api_change_password():
    username = session['username']
    old_pass = request.form.get('old_password', '').strip()
    new_pass = request.form.get('new_password', '').strip()
    confirm_pass = request.form.get('confirm_password', '').strip()

    if not old_pass or not new_pass:
        return jsonify({'success': False, 'error': 'Please fill all password fields.'}), 400
    if new_pass != confirm_pass:
        return jsonify({'success': False, 'error': 'New passwords do not match.'}), 400
    if len(new_pass) < 4:
        return jsonify({'success': False, 'error': 'New password must be at least 4 characters.'}), 400

    ok, msg = db.change_password(username, old_pass, new_pass)
    if ok:
        return jsonify({'success': True, 'message': msg})
    else:
        return jsonify({'success': False, 'error': msg}), 400

@app.route('/history/delete/<int:scan_id>', methods=['POST'])
@app.route('/api/history/delete/<int:scan_id>', methods=['POST', 'DELETE'])
@login_required
def api_delete_scan(scan_id):
    username = session['username']
    db.delete_scan(scan_id, username)
    if request.path.startswith('/api/') or request.headers.get('X-Requested-With') == 'XMLHttpRequest' or request.is_json:
        return jsonify({'success': True, 'message': 'Scan record deleted.'})
    flash('Scan record removed from audit log.', 'info')
    return redirect(url_for('history'))

@app.route('/history/clear', methods=['POST'])
@app.route('/api/history/clear', methods=['POST'])
@login_required
def api_clear_history():
    username = session['username']
    db.clear_all_history(username)
    if request.path.startswith('/api/') or request.headers.get('X-Requested-With') == 'XMLHttpRequest' or request.is_json:
        return jsonify({'success': True, 'message': 'Scan history cleared.'})
    flash('All audit logs cleared successfully.', 'success')
    return redirect(url_for('history'))

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    print(f"Starting Multi-Modal Deepfake Detection Web Application on port {port}...")
    app.run(host='0.0.0.0', port=port, debug=False)
