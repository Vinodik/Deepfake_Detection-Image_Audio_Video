import os
import cv2
import numpy as np
import scipy.io.wavfile as wavfile
import subprocess

def create_sample_files():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    samples_dir = os.path.join(base_dir, 'static', 'samples')
    os.makedirs(samples_dir, exist_ok=True)

    # 1. Real Image Sample: Natural photographic portrait with natural texture, lighting, and gradients
    real_img_path = os.path.join(samples_dir, 'sample_real_image.jpg')
    h, w = 384, 384
    img_real = np.zeros((h, w, 3), dtype=np.uint8)
    # Background gradient
    for y in range(h):
        for x in range(w):
            img_real[y, x] = [int(160 + 30 * np.sin(x / 60)), int(180 + 20 * np.cos(y / 50)), int(200 + 25 * np.sin((x+y)/80))]
    # Natural face oval
    cv2.ellipse(img_real, (192, 185), (90, 115), 0, 0, 360, (190, 210, 240), -1)
    # Natural eyes
    cv2.ellipse(img_real, (155, 160), (18, 10), 0, 0, 360, (240, 240, 240), -1)
    cv2.circle(img_real, (155, 160), 8, (60, 40, 20), -1)
    cv2.circle(img_real, (157, 158), 2, (255, 255, 255), -1)
    cv2.ellipse(img_real, (229, 160), (18, 10), 0, 0, 360, (240, 240, 240), -1)
    cv2.circle(img_real, (229, 160), 8, (60, 40, 20), -1)
    cv2.circle(img_real, (231, 158), 2, (255, 255, 255), -1)
    # Nose and mouth
    cv2.line(img_real, (192, 175), (192, 210), (150, 170, 200), 2)
    cv2.ellipse(img_real, (192, 240), (28, 12), 0, 0, 180, (110, 100, 190), -1)
    # Add subtle natural camera sensor grain/noise
    noise = np.random.normal(0, 3.5, (h, w, 3)).astype(np.float32)
    img_real = np.clip(img_real.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    cv2.imwrite(real_img_path, img_real, [int(cv2.IMWRITE_JPEG_QUALITY), 95])
    print(f"Created {real_img_path}")

    # 2. Deepfake Image Sample: Spliced face with typical GAN checkerboard upsampling artifacts & boundary blur
    fake_img_path = os.path.join(samples_dir, 'sample_deepfake_image.jpg')
    img_fake = img_real.copy()
    face_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.ellipse(face_mask, (192, 185), (85, 110), 0, 0, 360, 255, -1)
    
    # Unnatural blur in face region (autoencoder reconstruction)
    blurred_face = cv2.GaussianBlur(img_fake, (25, 25), 9.0)
    
    # Inject GAN checkerboard periodic artifact
    y_idx, x_idx = np.indices((h, w))
    checker = ((x_idx % 4 < 2) ^ (y_idx % 4 < 2)).astype(np.float32) * 28.0 - 14.0
    checker_3ch = np.stack([checker]*3, axis=-1)
    blurred_face = np.clip(blurred_face.astype(np.float32) + checker_3ch, 0, 255).astype(np.uint8)
    
    # Composite with harsh boundary edge
    for c in range(3):
        img_fake[:, :, c] = np.where(face_mask > 0, blurred_face[:, :, c], img_fake[:, :, c])
    # Add strong blending boundary artifact
    contours, _ = cv2.findContours(face_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(img_fake, contours, -1, (60, 80, 255), 4)
    cv2.imwrite(fake_img_path, img_fake, [int(cv2.IMWRITE_JPEG_QUALITY), 75])
    print(f"Created {fake_img_path}")

    # 3. Real Audio Sample: Natural human speech with realistic pitch contour and natural vibrato
    real_aud_path = os.path.join(samples_dir, 'sample_real_voice.wav')
    sr = 16000
    duration = 3.5
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    # Natural speaking fundamental frequency with moderate variation
    vibrato = 3.5 * np.sin(2 * np.pi * 5.0 * t)
    f0 = 135.0 + vibrato
    phase = 2 * np.pi * np.cumsum(f0) / sr
    signal_real = (
        0.50 * np.sin(phase) +
        0.28 * np.sin(2 * phase + 0.3) +
        0.16 * np.sin(3 * phase + 0.7) +
        0.08 * np.sin(4 * phase + 1.2)
    )
    # Natural smooth speech envelope
    envelope = np.clip(np.sin(2 * np.pi * 1.2 * t), 0, 1) ** 1.5
    signal_real = signal_real * envelope
    room_noise = np.random.normal(0, 0.005, len(t))
    signal_real = (signal_real + room_noise) * 0.7
    signal_real_int16 = np.int16(np.clip(signal_real, -1.0, 1.0) * 32767)
    wavfile.write(real_aud_path, sr, signal_real_int16)
    print(f"Created {real_aud_path}")

    # 4. Deepfake Audio Sample: Synthetic TTS voice with flat robotic pitch and phase buzzing
    fake_aud_path = os.path.join(samples_dir, 'sample_deepfake_voice.wav')
    f0_flat = 160.0  # Completely rigid synthetic pitch
    phase_flat = 2 * np.pi * f0_flat * t
    signal_fake = (
        0.60 * np.sin(phase_flat) +
        0.35 * np.sin(2 * phase_flat) +
        0.25 * np.sin(3 * phase_flat)
    )
    # Binary square gating (robotic)
    envelope_fake = (np.sin(2 * np.pi * 1.5 * t) > 0.0).astype(np.float32)
    signal_fake = signal_fake * envelope_fake
    buzz = 0.15 * np.sin(2 * np.pi * 1500 * t)
    signal_fake = (signal_fake + buzz) * 0.75
    signal_fake_int16 = np.int16(np.clip(signal_fake, -1.0, 1.0) * 32767)
    wavfile.write(fake_aud_path, sr, signal_fake_int16)
    print(f"Created {fake_aud_path}")

    # 5. Real Video Sample: 3-second consistent MP4 with natural motion
    real_vdo_path = os.path.join(samples_dir, 'sample_real_video.mp4')
    fps = 20
    num_frames = 60
    vw = cv2.VideoWriter(real_vdo_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (256, 256))
    for i in range(num_frames):
        frame = np.zeros((256, 256, 3), dtype=np.uint8)
        # Smooth gentle head motion
        cx = int(128 + 12 * np.sin(2 * np.pi * i / num_frames))
        cy = int(128 + 6 * np.cos(2 * np.pi * i / num_frames))
        # Draw face
        cv2.ellipse(frame, (cx, cy), (55, 75), 0, 0, 360, (200, 220, 240), -1)
        # Eyes
        cv2.circle(frame, (cx - 20, cy - 15), 6, (50, 40, 30), -1)
        cv2.circle(frame, (cx + 20, cy - 15), 6, (50, 40, 30), -1)
        # Mouth
        cv2.ellipse(frame, (cx, cy + 30), (16, 6), 0, 0, 180, (100, 80, 180), -1)
        # Consistent background
        for y in range(256):
            frame[y, :, 0] = np.clip(frame[y, :, 0] + int(y * 0.4), 0, 255)
        vw.write(frame)
    vw.release()
    print(f"Created {real_vdo_path}")

    # 6. Deepfake Video Sample: Video with temporal jitter, flickering face, and warping boundary
    fake_vdo_path = os.path.join(samples_dir, 'sample_deepfake_video.mp4')
    vw_fake = cv2.VideoWriter(fake_vdo_path, cv2.VideoWriter_fourcc(*'mp4v'), fps, (256, 256))
    for i in range(num_frames):
        frame = np.zeros((256, 256, 3), dtype=np.uint8)
        cx = int(128 + 12 * np.sin(2 * np.pi * i / num_frames))
        cy = int(128 + 6 * np.cos(2 * np.pi * i / num_frames))
        # Consistent background
        for y in range(256):
            frame[y, :, 0] = np.clip(frame[y, :, 0] + int(y * 0.4), 0, 255)
        
        # Deepfake face with random temporal jitter (frame flicker)
        jitter_x = int(cx + (np.random.randint(-4, 5) if i % 4 == 0 else 0))
        jitter_scale = 1.0 + (0.08 * (np.random.rand() - 0.5) if i % 3 == 0 else 0)
        
        # Face color flicker (inter-frame lighting mismatch)
        face_color = (int(190 + 35 * np.sin(i * 1.5)), 220, 240)
        cv2.ellipse(frame, (jitter_x, cy), (int(55 * jitter_scale), int(75 * jitter_scale)), 0, 0, 360, face_color, -1)
        # Face boundary seam artifact
        cv2.ellipse(frame, (jitter_x, cy), (int(55 * jitter_scale), int(75 * jitter_scale)), 0, 0, 360, (140, 150, 160), 2)
        # Eyes
        cv2.circle(frame, (jitter_x - 20, cy - 15), 6, (40, 30, 20), -1)
        cv2.circle(frame, (jitter_x + 20, cy - 15), 6, (40, 30, 20), -1)
        # Mouth
        cv2.ellipse(frame, (jitter_x, cy + 30), (16, 6), 0, 0, 180, (100, 80, 180), -1)
        vw_fake.write(frame)
    vw_fake.release()
    print(f"Created {fake_vdo_path}")

if __name__ == '__main__':
    create_sample_files()
