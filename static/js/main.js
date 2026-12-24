// Main Forensic Studio Interactive Engine
document.addEventListener('DOMContentLoaded', () => {
  initToasts();
  initModalityTabs();
  initDropzones();
  initSamplePresetTriggers();
  initProfileForms();
  initHistoryActions();
  initDashboardCharts();
});

// Toast Manager
function showToast(message, type = 'info') {
  const container = document.getElementById('toast-container');
  if (!container) return;

  const toast = document.createElement('div');
  toast.className = `alert-toast alert-${type}`;
  let icon = 'bi-info-circle';
  if (type === 'success') icon = 'bi-check-circle-fill';
  if (type === 'danger') icon = 'bi-exclamation-triangle-fill';
  if (type === 'warning') icon = 'bi-exclamation-circle-fill';

  toast.innerHTML = `<i class="bi ${icon}"></i> <span>${message}</span>`;
  container.appendChild(toast);

  setTimeout(() => {
    toast.style.opacity = '0';
    toast.style.transform = 'translateX(50px)';
    toast.style.transition = 'all 0.3s ease';
    setTimeout(() => toast.remove(), 300);
  }, 4000);
}

function initToasts() {
  // Auto dismiss flask server flashed toasts
  document.querySelectorAll('.alert-toast').forEach(toast => {
    setTimeout(() => {
      toast.style.opacity = '0';
      toast.style.transform = 'translateX(50px)';
      toast.style.transition = 'all 0.3s ease';
      setTimeout(() => toast.remove(), 300);
    }, 4500);
  });
}

// Modality Tab Management
let currentModality = 'image';

function initModalityTabs() {
  const tabBtns = document.querySelectorAll('.modality-tab-btn');
  tabBtns.forEach(btn => {
    btn.addEventListener('click', () => {
      tabBtns.forEach(b => b.classList.remove('active'));
      btn.classList.add('active');
      const mode = btn.dataset.mode;
      switchModality(mode);
    });
  });
}

function switchModality(mode) {
  currentModality = mode;
  document.querySelectorAll('.modality-panel').forEach(p => p.style.display = 'none');
  const target = document.getElementById(`panel-${mode}`);
  if (target) target.style.display = 'block';

  // Reset results when switching tabs
  const resultsCard = document.getElementById('results-card');
  if (resultsCard) resultsCard.style.display = 'none';
}

// Drag & Drop File Uploads
function initDropzones() {
  const dropzones = document.querySelectorAll('.dropzone-box');
  dropzones.forEach(zone => {
    const input = zone.querySelector('input[type="file"]');
    if (!input) return;

    zone.addEventListener('click', (e) => {
      if (e.target !== input) input.click();
    });

    zone.addEventListener('dragover', (e) => {
      e.preventDefault();
      zone.classList.add('drag-over');
    });

    zone.addEventListener('dragleave', () => {
      zone.classList.remove('drag-over');
    });

    zone.addEventListener('drop', (e) => {
      e.preventDefault();
      zone.classList.remove('drag-over');
      if (e.dataTransfer.files.length > 0) {
        input.files = e.dataTransfer.files;
        handleFileUpload(input.files[0], zone.dataset.mode);
      }
    });

    input.addEventListener('change', () => {
      if (input.files.length > 0) {
        handleFileUpload(input.files[0], zone.dataset.mode);
      }
    });
  });
}

// 1-Click Preset Triggers
function initSamplePresetTriggers() {
  document.querySelectorAll('.preset-chip').forEach(chip => {
    chip.addEventListener('click', () => {
      const mode = chip.dataset.mode;
      const sample = chip.dataset.sample;
      runDetectionWithSample(mode, sample);
    });
  });
}

// Detection Request Pipeline
async function handleFileUpload(file, mode) {
  if (!file) return;
  const formData = new FormData();
  formData.append('file', file);
  formData.append('is_sample', 'false');

  startScanningTelemetry(file.name);

  try {
    const response = await fetch(`/api/detect/${mode}`, {
      method: 'POST',
      body: formData
    });
    const result = await response.json();
    if (result.success) {
      renderResults(result, mode);
    } else {
      showToast(result.error || 'Forensic analysis failed.', 'danger');
      stopScanningTelemetry();
    }
  } catch (err) {
    showToast(`Error communicating with detection engine: ${err.message}`, 'danger');
    stopScanningTelemetry();
  }
}

async function runDetectionWithSample(mode, sampleFilename) {
  const formData = new FormData();
  formData.append('is_sample', 'true');
  formData.append('sample_name', sampleFilename);

  startScanningTelemetry(sampleFilename);

  try {
    const response = await fetch(`/api/detect/${mode}`, {
      method: 'POST',
      body: formData
    });
    const result = await response.json();
    if (result.success) {
      renderResults(result, mode);
    } else {
      showToast(result.error || 'Sample analysis failed.', 'danger');
      stopScanningTelemetry();
    }
  } catch (err) {
    showToast(`Error running preset sample: ${err.message}`, 'danger');
    stopScanningTelemetry();
  }
}

// Telemetry & Scan Simulation
function startScanningTelemetry(filename) {
  const progressBox = document.getElementById('scan-progress-box');
  const dropzoneWrap = document.getElementById('dropzone-wrapper');
  const resultsCard = document.getElementById('results-card');

  if (dropzoneWrap) dropzoneWrap.style.display = 'none';
  if (resultsCard) resultsCard.style.display = 'none';
  if (progressBox) {
    progressBox.style.display = 'block';
    const statusText = document.getElementById('telemetry-status-text');
    const filenameEl = document.getElementById('telemetry-filename');
    if (filenameEl) filenameEl.textContent = filename;

    const steps = [
      'Ingesting binary stream & preparing multimodal payload...',
      'Querying Google Gemini Neural Multimodal Engine...',
      'Deep biometric facial, vocal & temporal artifact inspection...',
      'Extracting spectral frequency matrices & generating forensic verdict...'
    ];
    let i = 0;
    const interval = setInterval(() => {
      i++;
      if (statusText && steps[i]) statusText.textContent = steps[i];
      if (i >= steps.length) clearInterval(interval);
    }, 450);
  }
}

function stopScanningTelemetry() {
  const progressBox = document.getElementById('scan-progress-box');
  const dropzoneWrap = document.getElementById('dropzone-wrapper');
  if (progressBox) progressBox.style.display = 'none';
  if (dropzoneWrap) dropzoneWrap.style.display = 'block';
}

// Render Results Studio
function renderResults(res, mode) {
  stopScanningTelemetry();
  const resultsCard = document.getElementById('results-card');
  if (!resultsCard) return;

  resultsCard.style.display = 'block';

  // Verdict Banner Styling
  const banner = document.getElementById('verdict-banner');
  const badge = document.getElementById('verdict-badge');
  const title = document.getElementById('verdict-title');
  const gaugeNum = document.getElementById('confidence-gauge-num');

  const isFake = res.verdict === 'DEEPFAKE';

  if (isFake) {
    banner.className = 'verdict-banner deepfake';
    badge.className = 'verdict-badge badge-fake';
    badge.innerHTML = '<i class="bi bi-shield-x"></i> SYNTHETIC MANIPULATION DETECTED';
    title.textContent = `DEEPFAKE ${mode.toUpperCase()} CONFIRMED`;
    title.style.color = 'var(--accent-rose)';
  } else {
    banner.className = 'verdict-banner authentic';
    badge.className = 'verdict-badge badge-real';
    badge.innerHTML = '<i class="bi bi-shield-check"></i> AUTHENTIC BIOMETRIC VERIFIED';
    title.textContent = `GENUINE ${mode.toUpperCase()} CONFIRMED`;
    title.style.color = 'var(--accent-emerald)';
  }

  gaugeNum.textContent = `${res.confidence}%`;
  document.getElementById('res-filename').textContent = res.filename;
  document.getElementById('res-filesize').textContent = res.file_size;
  document.getElementById('res-time').textContent = `${res.processing_time}s`;

  // Populate Gemini Forensic Intelligence Card
  const engineBadge = document.getElementById('gemini-engine-badge');
  const summaryTitle = document.getElementById('gemini-summary-title');
  const obs1 = document.getElementById('gemini-obs-1');
  const obs2 = document.getElementById('gemini-obs-2');
  const reasoningText = document.getElementById('gemini-reasoning-text');

  if (res.metrics) {
    if (engineBadge && res.metrics.ai_engine) {
      engineBadge.innerHTML = `<i class="bi bi-stars"></i> ${res.metrics.ai_engine}`;
    }
    if (summaryTitle && res.metrics.forensic_summary) {
      summaryTitle.textContent = res.metrics.forensic_summary;
    }
    if (reasoningText && res.metrics.detailed_reasoning) {
      reasoningText.textContent = res.metrics.detailed_reasoning;
    }
    if (obs1) {
      obs1.textContent = res.metrics.facial_observations || res.metrics.vocal_characteristics || res.metrics.temporal_continuity || 'Normal verified characteristics.';
    }
    if (obs2) {
      obs2.textContent = res.metrics.frequency_observations || res.metrics.acoustic_anomalies || (res.metrics.analyzed_frames ? `${res.metrics.analyzed_frames} Chronological Keyframes Inspected for Temporal Inconsistencies` : 'Consistent camera sensor noise & natural frequency spectrum.');
    }
  }

  // Render Modality-Specific Evidence
  renderVisualEvidence(res, mode);
  renderMetricsTable(res.metrics);

  // Scroll smoothly to results
  resultsCard.scrollIntoView({ behavior: 'smooth' });
  showToast(`Forensic analysis complete: ${res.verdict} (${res.confidence}%)`, isFake ? 'danger' : 'success');
}

function renderVisualEvidence(res, mode) {
  const container = document.getElementById('visual-evidence-container');
  if (!container) return;
  container.innerHTML = '';

  if (mode === 'image' && res.visuals) {
    container.innerHTML = `
      <div class="visuals-grid">
        <div class="visual-item">
          <div class="visual-item-header">
            <span><i class="bi bi-person-bounding-box"></i> Inspection Frame / Face ROI</span>
            <span class="mono-font">Original</span>
          </div>
          <div class="visual-item-body">
            <img src="${res.visuals.original_hud}" alt="Original Frame" />
          </div>
        </div>
        <div class="visual-item">
          <div class="visual-item-header">
            <span><i class="bi bi-grid-3x3"></i> Gabor Filter Bank Heatmap</span>
            <span class="mono-font">16-Orientations</span>
          </div>
          <div class="visual-item-body">
            <img src="${res.visuals.gabor_heatmap}" alt="Gabor Texture Map" />
          </div>
        </div>
        <div class="visual-item">
          <div class="visual-item-header">
            <span><i class="bi bi-activity"></i> 2D FFT Power Spectrum</span>
            <span class="mono-font">Lattice Analysis</span>
          </div>
          <div class="visual-item-body">
            <img src="${res.visuals.fft_spectrum}" alt="FFT Spectrum" />
          </div>
        </div>
        <div class="visual-item">
          <div class="visual-item-header">
            <span><i class="bi bi-layers-half"></i> Error Level Analysis (ELA)</span>
            <span class="mono-font">Compression Diff</span>
          </div>
          <div class="visual-item-body">
            <img src="${res.visuals.ela_heatmap}" alt="ELA Heatmap" />
          </div>
        </div>
      </div>
    `;
  } else if (mode === 'audio') {
    container.innerHTML = `
      <div class="visuals-grid" style="grid-template-columns: 1fr 1fr;">
        <div class="visual-item">
          <div class="visual-item-header">
            <span><i class="bi bi-soundwave"></i> Interactive Acoustic Waveform</span>
            <span class="mono-font">Normalized Amplitude</span>
          </div>
          <div class="visual-item-body" style="padding: 20px; background: #070913;">
            <canvas id="waveformCanvas" width="400" height="180" style="width: 100%; height: 180px;"></canvas>
          </div>
        </div>
        <div class="visual-item">
          <div class="visual-item-header">
            <span><i class="bi bi-bar-chart"></i> STFT Spectrogram Matrix</span>
            <span class="mono-font">MFCC Domain</span>
          </div>
          <div class="visual-item-body">
            <img src="${res.spectrogram_url}" alt="Spectrogram" style="max-height: 200px;" />
          </div>
        </div>
      </div>
    `;
    drawWaveformCanvas(res.waveform || []);
  } else if (mode === 'video') {
    let timelineHTML = '';
    if (res.timeline && res.timeline.length > 0) {
      timelineHTML = `
        <div class="visual-item" style="grid-column: 1 / -1; margin-bottom: 20px;">
          <div class="visual-item-header">
            <span><i class="bi bi-clock-history"></i> Temporal Frame Consistency Risk Curve</span>
            <span class="mono-font">${res.metrics.analyzed_frames} Frames Analyzed</span>
          </div>
          <div class="visual-item-body" style="padding: 20px; background: #070913;">
            <canvas id="videoTimelineCanvas" width="800" height="140" style="width: 100%; height: 140px;"></canvas>
          </div>
        </div>
      `;
    }

    let flaggedHTML = '';
    if (res.flagged_frames && res.flagged_frames.length > 0) {
      flaggedHTML = res.flagged_frames.map(f => `
        <div class="visual-item">
          <div class="visual-item-header">
            <span><i class="bi bi-camera-video"></i> Frame #${f.frame_idx} (${f.timestamp}s)</span>
            <span class="badge ${f.risk > 50 ? 'bg-danger' : 'bg-success'}">${f.risk}% Risk</span>
          </div>
          <div class="visual-item-body">
            <img src="${f.thumbnail}" alt="Frame Thumbnail" />
          </div>
        </div>
      `).join('');
    }

    container.innerHTML = `
      ${timelineHTML}
      <div class="visuals-grid">
        ${flaggedHTML}
      </div>
    `;

    if (res.timeline) drawVideoTimelineCanvas(res.timeline);
  }
}

function drawWaveformCanvas(samples) {
  const canvas = document.getElementById('waveformCanvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const w = canvas.width;
  const h = canvas.height;

  ctx.clearRect(0, 0, w, h);
  ctx.strokeStyle = '#00f2fe';
  ctx.lineWidth = 2;
  ctx.beginPath();

  const step = w / samples.length;
  const midY = h / 2;

  samples.forEach((val, i) => {
    const x = i * step;
    const y = midY + val * (midY - 10);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.stroke();

  // Glow line
  ctx.strokeStyle = 'rgba(0, 242, 254, 0.4)';
  ctx.lineWidth = 5;
  ctx.stroke();
}

function drawVideoTimelineCanvas(scores) {
  const canvas = document.getElementById('videoTimelineCanvas');
  if (!canvas) return;
  const ctx = canvas.getContext('2d');
  const w = canvas.width;
  const h = canvas.height;

  ctx.clearRect(0, 0, w, h);

  // Draw threshold line
  ctx.strokeStyle = 'rgba(255, 0, 85, 0.4)';
  ctx.setLineDash([4, 4]);
  ctx.beginPath();
  const threshY = h * (1 - 0.5);
  ctx.moveTo(0, threshY);
  ctx.lineTo(w, threshY);
  ctx.stroke();
  ctx.setLineDash([]);

  // Draw risk curve
  ctx.beginPath();
  const step = w / (scores.length - 1 || 1);
  scores.forEach((val, i) => {
    const x = i * step;
    const y = h - (val * (h - 20) + 10);
    if (i === 0) ctx.moveTo(x, y);
    else ctx.lineTo(x, y);
  });
  ctx.strokeStyle = '#9d4edd';
  ctx.lineWidth = 3;
  ctx.stroke();

  // Highlight points
  scores.forEach((val, i) => {
    const x = i * step;
    const y = h - (val * (h - 20) + 10);
    ctx.fillStyle = val > 0.5 ? '#ff0055' : '#00e676';
    ctx.beginPath();
    ctx.arc(x, y, 4, 0, Math.PI * 2);
    ctx.fill();
  });
}

function renderMetricsTable(metrics) {
  const tbody = document.getElementById('metrics-tbody');
  if (!tbody) return;
  tbody.innerHTML = '';

  const labels = {
    gabor_energy: 'Gabor Response Energy Index',
    gabor_texture_std: 'Texture Frequency Variance (σ)',
    fft_peak_ratio: 'High-Frequency Lattice Spike Ratio',
    face_detected: 'Facial Biometric Region Present',
    noise_variance_ratio: 'PRNU Sensor Noise Ratio (Face vs Background)',
    blur_disparity_ratio: 'Laplacian Sharpness Disparity Ratio',
    ela_compression_mean: 'ELA Compression Artifact Density',
    pitch_jitter_pct: 'Pitch Jitter Micro-tremor (%)',
    mfcc_mean: 'MFCC Acoustic Vector Mean',
    mfcc_variance: 'MFCC Acoustic Variance (Var)',
    spectral_centroid_hz: 'Spectral Centroid Frequency (Hz)',
    zero_crossing_rate: 'Zero Crossing Rate (ZCR)',
    total_frames: 'Total Stream Frames Count',
    analyzed_frames: 'Temporal Keyframes Analyzed',
    avg_temporal_jitter: 'Inter-frame MSE Difference',
    jitter_variance: 'Temporal Warp Variance'
  };

  for (const [key, val] of Object.entries(metrics)) {
    const row = document.createElement('tr');
    const displayLabel = labels[key] || key.replace(/_/g, ' ').toUpperCase();
    row.innerHTML = `
      <td><strong>${displayLabel}</strong></td>
      <td class="mono-font" style="color: var(--accent-cyan); font-weight: 600;">${val}</td>
    `;
    tbody.appendChild(row);
  }
}

// User Profile Actions
function initProfileForms() {
  const profileForm = document.getElementById('profile-edit-form');
  if (profileForm) {
    profileForm.addEventListener('submit', async (e) => {
      e.preventDefault();
      const formData = new FormData(profileForm);
      try {
        const res = await fetch('/api/profile/update', {
          method: 'POST',
          body: formData
        });
        const data = await res.json();
        if (data.success) {
          showToast(data.message, 'success');
          setTimeout(() => location.reload(), 800);
        } else {
          showToast(data.error, 'danger');
        }
      } catch (err) {
        showToast('Error saving profile.', 'danger');
      }
    });
  }

  const pwdForm = document.getElementById('password-change-form');
  if (pwdForm) {
    pwdForm.addEventListener('submit', async (e) => {
      e.preventDefault();
      const formData = new FormData(pwdForm);
      try {
        const res = await fetch('/api/profile/password', {
          method: 'POST',
          body: formData
        });
        const data = await res.json();
        if (data.success) {
          showToast(data.message, 'success');
          pwdForm.reset();
        } else {
          showToast(data.error, 'danger');
        }
      } catch (err) {
        showToast('Error changing password.', 'danger');
      }
    });
  }
}

// History Actions
function initHistoryActions() {
  // Handled cleanly via modal and inline handlers in history.html
}

// Dashboard Charts
function initDashboardCharts() {
  const canvas = document.getElementById('modalityPieCanvas');
  if (!canvas) return;

  const imgCount = parseInt(canvas.dataset.img || '0');
  const audCount = parseInt(canvas.dataset.aud || '0');
  const vdoCount = parseInt(canvas.dataset.vdo || '0');
  const total = imgCount + audCount + vdoCount || 1;

  const ctx = canvas.getContext('2d');
  const cx = canvas.width / 2;
  const cy = canvas.height / 2;
  const r = 70;

  let start = 0;
  const slices = [
    { count: imgCount, color: '#00f2fe' },
    { count: audCount, color: '#9d4edd' },
    { count: vdoCount, color: '#00e676' }
  ];

  slices.forEach(slice => {
    const sliceAngle = (slice.count / total) * 2 * Math.PI;
    ctx.fillStyle = slice.color;
    ctx.beginPath();
    ctx.moveTo(cx, cy);
    ctx.arc(cx, cy, r, start, start + sliceAngle);
    ctx.closePath();
    ctx.fill();
    start += sliceAngle;
  });

  // Inner hole for donut chart
  ctx.fillStyle = '#0d1124';
  ctx.beginPath();
  ctx.arc(cx, cy, 45, 0, Math.PI * 2);
  ctx.fill();
}
