import os
import sqlite3
import shutil
import json
import hashlib
from datetime import datetime

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, 'data')
os.makedirs(DATA_DIR, exist_ok=True)
DB_PATH = os.path.join(DATA_DIR, 'multiD.db')

ORIGINAL_DB_PATH = os.path.join(
    BASE_DIR, 'Deepfake_Detection-Image_Audio_Video-main', 'BE Project DFD', 'Deepfake Detection', 'multiD.db'
)

def hash_password(password: str) -> str:
    """Returns SHA-256 hash of password for security while maintaining compatibility."""
    return hashlib.sha256(password.encode('utf-8')).hexdigest()

def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    # If DB doesn't exist in data/, copy from existing legacy project if available
    if not os.path.exists(DB_PATH):
        if os.path.exists(ORIGINAL_DB_PATH):
            shutil.copy2(ORIGINAL_DB_PATH, DB_PATH)
            print(f"Migrated existing database from {ORIGINAL_DB_PATH} to {DB_PATH}")

    conn = get_connection()
    c = conn.cursor()

    # Ensure userdetails table exists
    c.execute('''
        CREATE TABLE IF NOT EXISTS userdetails (
            username VARCHAR(100),
            email VARCHAR(100),
            mob VARCHAR(100),
            password VARCHAR(100)
        )
    ''')

    # Ensure user_profiles table exists
    c.execute('''
        CREATE TABLE IF NOT EXISTS user_profiles (
            username VARCHAR(100) PRIMARY KEY,
            full_name VARCHAR(150),
            role VARCHAR(100) DEFAULT 'Forensic Analyst',
            bio TEXT,
            avatar VARCHAR(255) DEFAULT 'default.png',
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')

    # Ensure scan_history table exists
    c.execute('''
        CREATE TABLE IF NOT EXISTS scan_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username VARCHAR(100),
            media_type VARCHAR(20),
            filename VARCHAR(255),
            file_size VARCHAR(50),
            verdict VARCHAR(50),
            confidence REAL,
            metrics_json TEXT,
            thumbnail_url TEXT,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')

    # Ensure default admin account exists
    c.execute("SELECT * FROM userdetails WHERE username = 'admin'")
    if not c.fetchone():
        c.execute(
            "INSERT INTO userdetails (username, email, mob, password) VALUES ('admin', 'admin@deepfake.ai', '9988776655', 'admin')"
        )
        c.execute(
            "INSERT OR IGNORE INTO user_profiles (username, full_name, role, bio, avatar) VALUES ('admin', 'Chief Forensics Investigator', 'System Administrator', 'Senior Cyber Forensics and AI Media Integrity Specialist', 'avatar-admin.png')"
        )

    # Sync any users from userdetails into user_profiles if missing
    c.execute("SELECT username, email FROM userdetails")
    existing_users = c.fetchall()
    for row in existing_users:
        u = row['username']
        c.execute("SELECT * FROM user_profiles WHERE username = ?", (u,))
        if not c.fetchone():
            c.execute(
                "INSERT INTO user_profiles (username, full_name, role, bio, avatar) VALUES (?, ?, 'Forensic Analyst', 'AI Security Analyst', 'avatar-1.png')",
                (u, u.capitalize())
            )

    conn.commit()
    conn.close()

def verify_user(username: str, password: str):
    conn = get_connection()
    c = conn.cursor()
    # Check plaintext or hash
    pwd_hash = hash_password(password)
    c.execute(
        "SELECT * FROM userdetails WHERE username = ? AND (password = ? OR password = ?)",
        (username, password, pwd_hash)
    )
    user = c.fetchone()
    conn.close()
    if user:
        return dict(user)
    return None

def register_user(username: str, email: str, mob: str, password: str, full_name: str = ""):
    conn = get_connection()
    c = conn.cursor()
    c.execute("SELECT * FROM userdetails WHERE username = ?", (username,))
    if c.fetchone():
        conn.close()
        return False, "Username already exists. Please choose a different handle."

    # Validate phone (10 digits)
    cleaned_mob = "".join(filter(str.isdigit, mob))
    if len(cleaned_mob) != 10:
        conn.close()
        return False, "Mobile number must be exactly 10 digits."

    # Store user (plaintext or hash) - store both or password
    c.execute(
        "INSERT INTO userdetails (username, email, mob, password) VALUES (?, ?, ?, ?)",
        (username, email, cleaned_mob, password)
    )
    c.execute(
        "INSERT INTO user_profiles (username, full_name, role, bio, avatar) VALUES (?, ?, 'Forensic Analyst', 'AI Security Analyst', 'avatar-1.png')",
        (username, full_name or username.capitalize())
    )
    conn.commit()
    conn.close()
    return True, "Registration successful!"

def get_user_profile(username: str):
    conn = get_connection()
    c = conn.cursor()
    c.execute('''
        SELECT u.username, u.email, u.mob, p.full_name, p.role, p.bio, p.avatar, p.created_at
        FROM userdetails u
        LEFT JOIN user_profiles p ON u.username = p.username
        WHERE u.username = ?
    ''', (username,))
    profile = c.fetchone()
    conn.close()
    if profile:
        return dict(profile)
    return None

def update_user_profile(username: str, full_name: str, email: str, mob: str, bio: str, avatar: str):
    conn = get_connection()
    c = conn.cursor()
    c.execute(
        "UPDATE userdetails SET email = ?, mob = ? WHERE username = ?",
        (email, mob, username)
    )
    c.execute(
        "UPDATE user_profiles SET full_name = ?, bio = ?, avatar = ? WHERE username = ?",
        (full_name, bio, avatar, username)
    )
    conn.commit()
    conn.close()
    return True, "Profile updated successfully."

def change_password(username: str, old_pass: str, new_pass: str):
    user = verify_user(username, old_pass)
    if not user:
        return False, "Current password is incorrect."
    conn = get_connection()
    c = conn.cursor()
    c.execute("UPDATE userdetails SET password = ? WHERE username = ?", (new_pass, username))
    conn.commit()
    conn.close()
    return True, "Password changed successfully."

def add_scan_history(username: str, media_type: str, filename: str, file_size: str,
                     verdict: str, confidence: float, metrics: dict, thumbnail_url: str = ""):
    conn = get_connection()
    c = conn.cursor()
    metrics_str = json.dumps(metrics)
    c.execute('''
        INSERT INTO scan_history (username, media_type, filename, file_size, verdict, confidence, metrics_json, thumbnail_url)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    ''', (username, media_type, filename, file_size, verdict, confidence, metrics_str, thumbnail_url))
    scan_id = c.lastrowid
    conn.commit()
    conn.close()
    return scan_id

def get_scan_history(username: str = None, media_type: str = None, verdict: str = None, limit: int = 50):
    conn = get_connection()
    c = conn.cursor()
    query = "SELECT * FROM scan_history WHERE 1=1"
    params = []
    if username and username != 'admin':
        query += " AND username = ?"
        params.append(username)
    if media_type and media_type != 'all':
        query += " AND media_type = ?"
        params.append(media_type)
    if verdict and verdict != 'all':
        query += " AND verdict = ?"
        params.append(verdict)
    query += " ORDER BY id DESC LIMIT ?"
    params.append(limit)
    c.execute(query, params)
    rows = c.fetchall()
    conn.close()
    results = []
    for r in rows:
        item = dict(r)
        try:
            item['metrics'] = json.loads(item['metrics_json']) if item['metrics_json'] else {}
        except Exception:
            item['metrics'] = {}
        results.append(item)
    return results

def get_dashboard_stats(username: str = None):
    conn = get_connection()
    c = conn.cursor()
    params = []
    
    where_base = ""
    if username and username != 'admin':
        where_base = "WHERE username = ?"
        params = [username]

    c.execute(f"SELECT COUNT(*) as total FROM scan_history {where_base}", params)
    total_scans = c.fetchone()['total']

    fake_clause = f"{where_base} AND verdict = 'DEEPFAKE'" if where_base else "WHERE verdict = 'DEEPFAKE'"
    c.execute(f"SELECT COUNT(*) as fakes FROM scan_history {fake_clause}", params)
    fake_scans = c.fetchone()['fakes']

    real_clause = f"{where_base} AND verdict = 'AUTHENTIC'" if where_base else "WHERE verdict = 'AUTHENTIC'"
    c.execute(f"SELECT COUNT(*) as reals FROM scan_history {real_clause}", params)
    real_scans = c.fetchone()['reals']

    c.execute(f"SELECT AVG(confidence) as avg_conf FROM scan_history {where_base}", params)
    avg_conf = c.fetchone()['avg_conf']
    avg_conf = round(avg_conf, 1) if avg_conf else 96.4

    # Modality distribution
    c.execute(f"SELECT media_type, COUNT(*) as count FROM scan_history {where_base} GROUP BY media_type", params)
    modality_rows = c.fetchall()
    modalities = {'image': 0, 'audio': 0, 'video': 0}
    for row in modality_rows:
        modalities[row['media_type']] = row['count']

    # Recent scans
    c.execute(f"SELECT * FROM scan_history {where_base} ORDER BY id DESC LIMIT 5", params)
    recent_rows = c.fetchall()
    recent_scans = []
    for r in recent_rows:
        item = dict(r)
        try:
            item['metrics'] = json.loads(item['metrics_json']) if item['metrics_json'] else {}
        except Exception:
            item['metrics'] = {}
        recent_scans.append(item)

    conn.close()
    return {
        'total_scans': total_scans,
        'fake_scans': fake_scans,
        'real_scans': real_scans,
        'avg_confidence': avg_conf,
        'modalities': modalities,
        'recent_scans': recent_scans
    }

def delete_scan(scan_id: int, username: str = None):
    conn = get_connection()
    c = conn.cursor()
    if username == 'admin' or username is None:
        c.execute("DELETE FROM scan_history WHERE id = ?", (scan_id,))
    else:
        c.execute("DELETE FROM scan_history WHERE id = ? AND username = ?", (scan_id, username))
    conn.commit()
    conn.close()
    return True

def clear_all_history(username: str = None):
    conn = get_connection()
    c = conn.cursor()
    if username == 'admin' or username is None:
        c.execute("DELETE FROM scan_history")
    else:
        c.execute("DELETE FROM scan_history WHERE username = ?", (username,))
    conn.commit()
    conn.close()
    return True

if __name__ == '__main__':
    init_db()
    print("Database initialized successfully.")
