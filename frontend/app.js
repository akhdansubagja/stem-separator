(() => {
  'use strict';

  const STAGE_ORDER = ['Loading Model', 'Processing Audio', 'Exporting Stems', 'Done'];

  const state = {
    selectedFile: null,
    uploadedFileId: null,
    uploading: false,
    mode: '6',
    outputFormat: 'wav',
    currentJobId: null,
    eventSource: null,
    pollTimer: null,
    elapsedTimer: null,
    jobStartedAt: 0,

    // Multi-track player state
    jobData: null,
    tracks: [], // { name, label, label_id, color, url, download_url, size_bytes, peaks, audio, volume, muted, solo, canvas }
    isPlaying: false,
    duration: 0,
    masterVolume: 1.0,
    loop: false,
    rafId: null,
    isSeeking: false,
  };

  // DOM helpers
  const $ = (id) => document.getElementById(id);

  function fmtTime(sec) {
    if (!Number.isFinite(sec) || sec < 0) return '00:00';
    const total = Math.floor(sec);
    const m = Math.floor(total / 60);
    const s = total % 60;
    return `${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}`;
  }

  function fmtSize(bytes) {
    if (!bytes && bytes !== 0) return '-- MB';
    if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(0)} KB`;
    return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
  }

  function showAlert(msg, kind = 'error') {
    const banner = $('alertBanner');
    const text = $('alertText');
    text.textContent = msg;
    banner.className = 'rounded-xl border px-4 py-3 text-sm flex items-start justify-between gap-3 ' + (
      kind === 'warning'
        ? 'bg-amber-500/10 border-amber-500/30 text-amber-200'
        : kind === 'info'
          ? 'bg-sky-500/10 border-sky-500/30 text-sky-200'
          : 'bg-rose-500/10 border-rose-500/30 text-rose-200'
    );
  }

  function hideAlert() {
    $('alertBanner').classList.add('hidden');
  }

  // ---------- System & Hardware Diagnostics ----------
  async function loadSystemInfo() {
    try {
      const res = await fetch('/api/system');
      if (!res.ok) throw new Error('Gagal membaca info sistem');
      const data = await res.json();
      renderSystemBadge(data);
      renderHardwareModal(data);
      if (!data.ffmpeg?.available) {
        showAlert(data.ffmpeg?.hint || 'FFmpeg tidak ditemukan.', 'warning');
      }
    } catch (err) {
      $('hwStatusText').textContent = 'Offline / Error';
      $('hwStatusDot').className = 'w-2 h-2 rounded-full bg-rose-500';
    }
  }

  function shortDeviceLabel(dev) {
    if (dev === 'cuda') return 'NVIDIA CUDA';
    if (dev === 'xpu') return 'Intel Arc XPU';
    if (dev === 'ov_gpu') return 'Intel Arc OpenVINO';
    if (dev === 'mps') return 'Apple MPS';
    if (dev === 'coreml') return 'Apple CoreML';
    return 'CPU';
  }

  function shortModeLabel(mode) {
    if (mode === '6-roformer') return '6 STEM ULTRA';
    return `${mode} STEM`;
  }

  function renderSystemBadge(data) {
    const dot = $('hwStatusDot');
    const text = $('hwStatusText');
    const ram = $('ramBadge');
    const dev = data.recommended_device;
    const isGpu = dev && dev !== 'cpu';

    if (isGpu) {
      dot.className = 'w-2 h-2 rounded-full bg-emerald-400 shadow-[0_0_8px_#34d399]';
      text.textContent = `${shortDeviceLabel(dev)} Aktif`;
    } else if (data.acceleration?.openvino?.has_gpu || data.acceleration?.onnxruntime_directml?.available) {
      dot.className = 'w-2 h-2 rounded-full bg-sky-400';
      text.textContent = `CPU (DirectML/OV siap)`;
    } else {
      dot.className = 'w-2 h-2 rounded-full bg-amber-400';
      text.textContent = `CPU Fallback`;
    }

    if (data.memory) {
      ram.textContent = `RAM ${data.memory.available_gb}/${data.memory.total_gb} GB`;
      ram.classList.remove('hidden');
    }
  }

  function diagRow(label, value, ok) {
    const color = ok === true ? 'text-emerald-400' : ok === false ? 'text-rose-400' : 'text-slate-300';
    return `
      <div class="flex items-start justify-between gap-3 p-2.5 rounded-lg bg-obsidian/70 border border-borderDark">
        <span class="text-slate-400 shrink-0">${label}</span>
        <span class="font-mono text-right break-all ${color}">${value}</span>
      </div>`;
  }

  function renderHardwareModal(data) {
    const acc = data.acceleration || {};
    const cuda = acc.torch_cuda || {};
    const xpu = acc.torch_xpu || {};
    const mps = acc.torch_mps || {};
    const ov = acc.openvino || {};
    const dml = acc.onnxruntime_directml || {};
    const ff = data.ffmpeg || {};

    $('hardwareModalBody').innerHTML = [
      diagRow('Backend Aktif', data.recommended_label || '-', data.recommended_device !== 'cpu'),
      diagRow('OS / CPU', `${data.os} • ${data.cpu_cores} logical cores`, null),
      diagRow('RAM', `${data.memory?.available_gb} GB bebas / ${data.memory?.total_gb} GB total`, null),
      diagRow(
        'NVIDIA CUDA',
        cuda.available ? `${cuda.device_name} (torch ${cuda.torch_version})` : 'Tidak aktif',
        cuda.available ? true : null
      ),
      diagRow(
        'PyTorch Intel XPU',
        xpu.available ? `${xpu.device_name} (torch ${xpu.torch_version})` : 'Tidak aktif',
        xpu.available ? true : null
      ),
      diagRow(
        'Apple Silicon MPS',
        mps.available ? `${mps.device_name} (torch ${mps.torch_version})` : 'Tidak aktif',
        mps.available ? true : null
      ),
      diagRow(
        'OpenVINO',
        ov.available ? `v${ov.version} [${(ov.devices || []).join(', ')}]` : 'Tidak terpasang (opsional)',
        ov.available && ov.has_gpu ? true : null
      ),
      diagRow(
        'ONNX DirectML',
        dml.available ? `Aktif (v${dml.version})` : 'Tidak aktif (opsional)',
        dml.available ? true : null
      ),
      diagRow(
        'FFmpeg',
        ff.available ? `OK (${ff.source})` : 'Tidak ditemukan',
        ff.available
      ),
    ].join('');
  }

  // ---------- Upload & Drag-Drop ----------
  function setupUpload() {
    const dropZone = $('dropZone');
    const input = $('audioFileInput');

    dropZone.addEventListener('click', (e) => {
      if (e.target.closest('#btnClearFile')) return;
      input.click();
    });

    input.addEventListener('change', () => {
      if (input.files && input.files[0]) {
        handleFileSelected(input.files[0]);
      }
    });

    ['dragenter', 'dragover'].forEach((evt) => {
      dropZone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropZone.classList.add('drop-active');
      });
    });

    ['dragleave', 'drop'].forEach((evt) => {
      dropZone.addEventListener(evt, (e) => {
        e.preventDefault();
        dropZone.classList.remove('drop-active');
      });
    });

    dropZone.addEventListener('drop', (e) => {
      const files = e.dataTransfer?.files;
      if (files && files[0]) {
        handleFileSelected(files[0]);
      }
    });

    $('btnClearFile').addEventListener('click', (e) => {
      e.stopPropagation();
      resetSelectedFile();
    });
  }

  function resetSelectedFile() {
    state.selectedFile = null;
    state.uploadedFileId = null;
    state.uploading = false;
    $('audioFileInput').value = '';
    $('dropEmpty').classList.remove('hidden');
    $('dropPreview').classList.add('hidden');
    $('btnSeparate').disabled = true;
  }

  function previewLocalDuration(file) {
    return new Promise((resolve) => {
      const url = URL.createObjectURL(file);
      const a = new Audio();
      a.preload = 'metadata';
      a.onloadedmetadata = () => {
        URL.revokeObjectURL(url);
        resolve(Number.isFinite(a.duration) ? a.duration : 0);
      };
      a.onerror = () => {
        URL.revokeObjectURL(url);
        resolve(0);
      };
      a.src = url;
    });
  }

  async function handleFileSelected(file) {
    hideAlert();
    const ext = file.name.slice(file.name.lastIndexOf('.')).toLowerCase();
    if (!['.mp3', '.wav', '.flac', '.m4a'].includes(ext)) {
      showAlert(`Format "${ext || 'unknown'}" tidak didukung. Gunakan .mp3, .wav, .flac, atau .m4a.`);
      return;
    }

    state.selectedFile = file;
    state.uploadedFileId = null;
    state.uploading = true;
    $('btnSeparate').disabled = true;

    $('dropEmpty').classList.add('hidden');
    $('dropPreview').classList.remove('hidden');
    $('previewFilename').textContent = file.name;
    $('previewSize').textContent = fmtSize(file.size);
    $('previewMeta').textContent = ext.replace('.', '').toUpperCase();
    $('previewDuration').textContent = '--:--';
    $('uploadStateText').textContent = 'Mengunggah & membaca metadata audio...';
    $('uploadStateText').className = 'text-[11px] text-sky-400 mt-1.5';

    // Instant client duration preview
    previewLocalDuration(file).then((dur) => {
      if (state.selectedFile === file && dur > 0) {
        $('previewDuration').textContent = fmtTime(dur);
      }
    });

    try {
      const form = new FormData();
      form.append('file', file);
      const res = await fetch('/api/upload', { method: 'POST', body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Upload gagal');

      state.uploadedFileId = data.file_id;
      state.uploading = false;
      $('previewDuration').textContent = fmtTime(data.duration);
      $('previewSize').textContent = fmtSize(data.size_bytes);
      $('previewMeta').textContent = `${(data.sample_rate / 1000).toFixed(1)} kHz • ${data.channels}ch`;
      $('uploadStateText').textContent = 'Siap diproses';
      $('uploadStateText').className = 'text-[11px] text-emerald-400 mt-1.5';
      $('btnSeparate').disabled = false;
    } catch (err) {
      state.uploading = false;
      $('uploadStateText').textContent = 'Upload gagal';
      $('uploadStateText').className = 'text-[11px] text-rose-400 mt-1.5';
      showAlert(err.message);
    }
  }

  // ---------- Mode & Format Selection ----------
  function setupConfigControls() {
    document.querySelectorAll('.mode-card').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.mode = btn.dataset.mode;
        document.querySelectorAll('.mode-card').forEach((c) => {
          const active = c.dataset.mode === state.mode;
          const isUltra = c.dataset.mode === '6-roformer';
          if (active) {
            c.className = isUltra
              ? 'mode-card active text-left p-3.5 rounded-xl border-2 border-purple-500 bg-purple-500/10 transition cursor-pointer'
              : 'mode-card active text-left p-3.5 rounded-xl border-2 border-sky-500 bg-sky-500/10 transition cursor-pointer';
          } else {
            c.className = isUltra
              ? 'mode-card text-left p-3.5 rounded-xl border border-borderDark bg-obsidian/50 hover:border-purple-400/70 transition cursor-pointer'
              : 'mode-card text-left p-3.5 rounded-xl border border-borderDark bg-obsidian/50 hover:border-slate-500 transition cursor-pointer';
          }
        });
      });
    });

    document.querySelectorAll('.format-btn').forEach((btn) => {
      btn.addEventListener('click', () => {
        state.outputFormat = btn.dataset.format;
        document.querySelectorAll('.format-btn').forEach((b) => {
          const active = b.dataset.format === state.outputFormat;
          b.className = active
            ? 'format-btn px-3.5 py-1.5 rounded-lg text-xs font-medium bg-sky-500/20 text-sky-300 border border-sky-500/40 transition cursor-pointer'
            : 'format-btn px-3.5 py-1.5 rounded-lg text-xs font-medium text-slate-400 border border-transparent hover:text-white transition cursor-pointer';
        });
      });
    });

    $('btnToggleAdvanced').addEventListener('click', () => {
      const panel = $('advancedPanel');
      panel.classList.toggle('hidden');
      $('btnToggleAdvanced').textContent = panel.classList.contains('hidden')
        ? 'Opsi lanjutan ▾'
        : 'Opsi lanjutan ▴';
    });

    $('btnSeparate').addEventListener('click', startSeparation);
  }

  // ---------- Separation Job + SSE ----------
  function closeJobStreams() {
    if (state.eventSource) {
      state.eventSource.close();
      state.eventSource = null;
    }
    if (state.pollTimer) {
      clearInterval(state.pollTimer);
      state.pollTimer = null;
    }
    if (state.elapsedTimer) {
      clearInterval(state.elapsedTimer);
      state.elapsedTimer = null;
    }
  }

  async function startSeparation() {
    if (!state.uploadedFileId || state.uploading) return;
    hideAlert();
    stopPlayback();
    closeJobStreams();

    $('btnSeparate').disabled = true;
    $('progressSection').classList.remove('hidden');
    $('progressPulse').className = 'w-3 h-3 rounded-full bg-sky-400 animate-ping';
    $('progressTitle').textContent = `Memisahkan "${state.selectedFile?.name || 'Audio'}" (${state.mode} Stem)`;
    $('progressMessage').textContent = 'Menambahkan job ke antrean...';
    $('progressBar').style.width = '3%';
    $('progressPercent').textContent = '3%';
    $('progressElapsed').textContent = '00:00';
    $('progressDeviceBadge').textContent = $('deviceSelect').value.toUpperCase();
    updateStagePills('Loading Model');

    state.jobStartedAt = Date.now();
    state.elapsedTimer = setInterval(() => {
      $('progressElapsed').textContent = fmtTime((Date.now() - state.jobStartedAt) / 1000);
    }, 500);

    try {
      const form = new FormData();
      form.append('file_id', state.uploadedFileId);
      form.append('mode', state.mode);
      form.append('output_format', state.outputFormat);
      form.append('device', $('deviceSelect').value);
      form.append('segment', $('segmentSelect').value);

      const res = await fetch('/api/separate', { method: 'POST', body: form });
      const data = await res.json();
      if (!res.ok) throw new Error(data.detail || 'Gagal memulai proses pemisahan');

      state.currentJobId = data.job_id;
      subscribeToJob(data.job_id);
      $('progressSection').scrollIntoView({ behavior: 'smooth', block: 'nearest' });
    } catch (err) {
      closeJobStreams();
      $('btnSeparate').disabled = false;
      $('progressPulse').className = 'w-3 h-3 rounded-full bg-rose-500';
      $('progressMessage').textContent = err.message;
      showAlert(err.message);
    }
  }

  function subscribeToJob(jobId) {
    // Primary: Server-Sent Events (SSE)
    const es = new EventSource(`/api/jobs/${jobId}/events`);
    state.eventSource = es;

    es.onmessage = (event) => {
      try {
        const job = JSON.parse(event.data);
        applyJobUpdate(job);
      } catch (e) {
        console.warn('SSE parse error', e);
      }
    };

    es.onerror = () => {
      es.close();
      state.eventSource = null;
      // Fallback to polling if SSE drops
      if (!state.pollTimer) {
        state.pollTimer = setInterval(async () => {
          try {
            const r = await fetch(`/api/jobs/${jobId}`);
            if (r.ok) applyJobUpdate(await r.json());
          } catch {}
        }, 1200);
      }
    };
  }

  function updateStagePills(currentStage) {
    const idx = STAGE_ORDER.indexOf(currentStage);
    document.querySelectorAll('.stage-pill').forEach((pill) => {
      const stage = pill.dataset.stage;
      const pIdx = STAGE_ORDER.indexOf(stage);
      const dot = pill.querySelector('.stage-dot');
      if (currentStage === 'Done' || (idx >= 0 && pIdx < idx)) {
        pill.className = 'stage-pill flex items-center gap-2 px-3 py-2 rounded-lg border border-emerald-500/40 bg-emerald-500/10 text-emerald-300';
        dot.className = 'stage-dot w-2 h-2 rounded-full bg-emerald-400';
      } else if (stage === currentStage) {
        pill.className = 'stage-pill flex items-center gap-2 px-3 py-2 rounded-lg border border-sky-500/50 bg-sky-500/15 text-sky-200';
        dot.className = 'stage-dot w-2 h-2 rounded-full bg-sky-400 animate-pulse';
      } else {
        pill.className = 'stage-pill flex items-center gap-2 px-3 py-2 rounded-lg border border-borderDark bg-obsidian/60 text-slate-500';
        dot.className = 'stage-dot w-2 h-2 rounded-full bg-slate-600';
      }
    });
  }

  function applyJobUpdate(job) {
    const pct = Math.max(0, Math.min(100, Math.round(job.progress || 0)));
    $('progressBar').style.width = `${Math.max(2, pct)}%`;
    $('progressPercent').textContent = `${pct}%`;
    $('progressMessage').textContent = job.message || job.stage || '';
    if (job.device_used) {
      $('progressDeviceBadge').textContent = shortDeviceLabel(job.device_used);
    } else if (job.device_label) {
      $('progressDeviceBadge').textContent = job.device_label;
    }
    if (job.elapsed_seconds != null) {
      $('progressElapsed').textContent = fmtTime(job.elapsed_seconds);
    }
    updateStagePills(job.stage);

    if (job.status === 'done') {
      closeJobStreams();
      $('progressPulse').className = 'w-3 h-3 rounded-full bg-emerald-400';
      $('progressBar').classList.remove('progress-shimmer');
      $('progressBar').classList.add('bg-emerald-500');
      $('btnSeparate').disabled = !state.uploadedFileId;
      loadJobIntoMixer(job);
      refreshHistory();
      loadSystemInfo();
    } else if (job.status === 'error') {
      closeJobStreams();
      $('progressPulse').className = 'w-3 h-3 rounded-full bg-rose-500';
      $('progressBar').classList.remove('progress-shimmer');
      $('progressBar').classList.add('bg-rose-500');
      $('btnSeparate').disabled = !state.uploadedFileId;
      showAlert(job.error || job.message || 'Terjadi kesalahan saat pemisahan.');
    } else {
      $('progressBar').classList.add('progress-shimmer');
      $('progressBar').classList.remove('bg-emerald-500', 'bg-rose-500');
    }
  }

  // ---------- Multi-Track Synchronized Audio Player ----------
  function cleanupTracks() {
    stopPlayback();
    state.tracks.forEach((t) => {
      try {
        t.audio.pause();
        t.audio.src = '';
      } catch {}
    });
    state.tracks = [];
    $('tracksContainer').innerHTML = '';
  }

  function loadJobIntoMixer(job) {
    cleanupTracks();
    state.jobData = job;
    state.duration = job.duration || 0;

    $('mixerSection').classList.remove('hidden');
    $('mixerTitle').textContent = job.filename;
    $('mixerModeBadge').textContent = `${shortModeLabel(job.mode)} • ${job.output_format.toUpperCase()}`;
    const devUsed = job.device_used || 'cpu';
    const devLabel = shortDeviceLabel(devUsed);
    $('mixerDeviceBadge').textContent = devLabel;
    $('mixerDeviceBadge').className = devUsed !== 'cpu'
      ? 'text-[10px] font-mono px-2 py-0.5 rounded-full bg-emerald-500/15 text-emerald-300 border border-emerald-500/30'
      : 'text-[10px] font-mono px-2 py-0.5 rounded-full bg-amber-500/15 text-amber-300 border border-amber-500/30';
    $('mixerSubtitle').textContent = `Durasi ${fmtTime(job.duration)} • Selesai dalam ${fmtTime(job.elapsed_seconds)} (${job.elapsed_seconds}s) • Model ${job.model}`;
    $('btnDownloadAll').href = `/api/jobs/${job.job_id}/download-all`;
    $('timeCurrent').textContent = '00:00';
    $('timeTotal').textContent = fmtTime(state.duration);
    updateGlobalTimelineUI(0);

    const container = $('tracksContainer');
    job.stems.forEach((stem, idx) => {
      const audio = new Audio();
      audio.preload = 'auto';
      audio.src = stem.stream_url;
      audio.loop = state.loop;

      const track = {
        ...stem,
        audio,
        volume: 1.0,
        muted: false,
        solo: false,
        canvas: null,
        rowEl: null,
        btnMute: null,
        btnSolo: null,
        volLabel: null,
        meterEl: null,
      };

      if (idx === 0) {
        audio.addEventListener('loadedmetadata', () => {
          if (Number.isFinite(audio.duration) && audio.duration > 0) {
            state.duration = audio.duration;
            $('timeTotal').textContent = fmtTime(state.duration);
          }
        });
        audio.addEventListener('ended', () => {
          if (!state.loop) {
            stopPlayback();
            seekAll(0);
          }
        });
      }

      const row = buildTrackRow(track);
      container.appendChild(row);
      state.tracks.push(track);
    });

    // Draw initial waveforms after layout
    requestAnimationFrame(() => {
      drawAllWaveforms(0);
      applyMixGains();
    });

    $('mixerSection').scrollIntoView({ behavior: 'smooth', block: 'start' });
  }

  function buildTrackRow(track) {
    const row = document.createElement('div');
    row.className = 'px-4 sm:px-5 py-3.5 hover:bg-surfaceHover/60 transition flex flex-col lg:flex-row lg:items-center gap-3';
    track.rowEl = row;

    // Left controls (Label, M/S, Volume)
    const left = document.createElement('div');
    left.className = 'flex items-center gap-3 lg:w-72 shrink-0';
    left.innerHTML = `
      <div class="w-1.5 h-10 rounded-full shrink-0" style="background:${track.color}"></div>
      <div class="min-w-0 flex-1">
        <div class="flex items-center justify-between gap-2">
          <span class="text-sm font-semibold text-white truncate">${track.label}</span>
          <span class="text-[10px] text-slate-500 font-mono">${track.label_id}</span>
        </div>
        <div class="flex items-center gap-2 mt-1.5">
          <input type="range" min="0" max="1" step="0.01" value="1" class="studio-slider flex-1 track-vol" style="--thumb-color:${track.color}" />
          <span class="text-[10px] font-mono text-slate-400 w-8 text-right track-vol-label">100%</span>
        </div>
      </div>
      <div class="flex items-center gap-1.5 shrink-0">
        <button type="button" class="btn-mute w-8 h-8 rounded-lg border border-borderDark bg-obsidian/80 text-xs font-bold text-slate-400 hover:text-white transition cursor-pointer" title="Mute">M</button>
        <button type="button" class="btn-solo w-8 h-8 rounded-lg border border-borderDark bg-obsidian/80 text-xs font-bold text-slate-400 hover:text-white transition cursor-pointer" title="Solo">S</button>
      </div>
    `;

    // Waveform area
    const waveWrap = document.createElement('div');
    waveWrap.className = 'waveform-container flex-1 min-w-0';
    const canvas = document.createElement('canvas');
    canvas.className = 'waveform-canvas';
    waveWrap.appendChild(canvas);
    track.canvas = canvas;

    // Right download
    const right = document.createElement('div');
    right.className = 'flex items-center justify-between lg:justify-end gap-2 lg:w-28 shrink-0';
    right.innerHTML = `
      <span class="text-[10px] font-mono text-slate-500">${fmtSize(track.size_bytes)}</span>
      <a href="${track.download_url}" download title="Download ${track.label}" class="w-8 h-8 rounded-lg bg-surface hover:bg-sky-500/20 border border-borderDark hover:border-sky-500/40 flex items-center justify-center text-slate-300 hover:text-sky-300 transition">
        <svg class="w-4 h-4" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2">
          <path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>
          <polyline points="7 10 12 15 17 10"/>
          <line x1="12" y1="15" x2="12" y2="3"/>
        </svg>
      </a>
    `;

    // Wire events
    const volSlider = left.querySelector('.track-vol');
    const volLabel = left.querySelector('.track-vol-label');
    const btnMute = left.querySelector('.btn-mute');
    const btnSolo = left.querySelector('.btn-solo');
    track.btnMute = btnMute;
    track.btnSolo = btnSolo;
    track.volLabel = volLabel;

    volSlider.addEventListener('input', () => {
      track.volume = parseFloat(volSlider.value);
      volLabel.textContent = `${Math.round(track.volume * 100)}%`;
      applyMixGains();
    });

    btnMute.addEventListener('click', () => {
      track.muted = !track.muted;
      if (track.muted) track.solo = false;
      applyMixGains();
    });

    btnSolo.addEventListener('click', () => {
      track.solo = !track.solo;
      if (track.solo) track.muted = false;
      applyMixGains();
    });

    // Click / drag waveform to seek all tracks
    const seekFromPointer = (ev) => {
      const rect = waveWrap.getBoundingClientRect();
      const ratio = Math.max(0, Math.min(1, (ev.clientX - rect.left) / rect.width));
      seekAll(ratio * state.duration);
    };
    waveWrap.addEventListener('pointerdown', (ev) => {
      state.isSeeking = true;
      waveWrap.setPointerCapture(ev.pointerId);
      seekFromPointer(ev);
    });
    waveWrap.addEventListener('pointermove', (ev) => {
      if (state.isSeeking) seekFromPointer(ev);
    });
    waveWrap.addEventListener('pointerup', () => {
      state.isSeeking = false;
    });

    row.appendChild(left);
    row.appendChild(waveWrap);
    row.appendChild(right);
    return row;
  }

  function applyMixGains() {
    const anySolo = state.tracks.some((t) => t.solo);
    state.tracks.forEach((t) => {
      const audible = anySolo ? t.solo : !t.muted;
      t.audio.muted = !audible;
      t.audio.volume = audible ? Math.max(0, Math.min(1, t.volume * state.masterVolume)) : 0;

      if (t.btnMute) {
        t.btnMute.className = t.muted
          ? 'btn-mute w-8 h-8 rounded-lg border border-rose-500/60 bg-rose-500/20 text-xs font-bold text-rose-300 transition cursor-pointer'
          : 'btn-mute w-8 h-8 rounded-lg border border-borderDark bg-obsidian/80 text-xs font-bold text-slate-400 hover:text-white transition cursor-pointer';
      }
      if (t.btnSolo) {
        t.btnSolo.className = t.solo
          ? 'btn-solo w-8 h-8 rounded-lg border border-amber-400/70 bg-amber-400/20 text-xs font-bold text-amber-300 transition cursor-pointer'
          : 'btn-solo w-8 h-8 rounded-lg border border-borderDark bg-obsidian/80 text-xs font-bold text-slate-400 hover:text-white transition cursor-pointer';
      }
      if (t.canvas) {
        t.canvas.style.opacity = audible ? '1' : '0.28';
      }
    });
  }

  function drawTrackWaveform(track, progressRatio) {
    const canvas = track.canvas;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    if (rect.width < 10 || rect.height < 10) return;

    const dpr = window.devicePixelRatio || 1;
    const w = Math.floor(rect.width * dpr);
    const h = Math.floor(rect.height * dpr);
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }

    const ctx = canvas.getContext('2d');
    ctx.clearRect(0, 0, w, h);

    const peaks = track.peaks || [];
    const n = peaks.length || 1;
    const gap = Math.max(1, Math.floor(dpr));
    const barW = Math.max(1, (w - gap * (n - 1)) / n);
    const midY = h / 2;

    for (let i = 0; i < n; i++) {
      const val = peaks[i] ?? 0.05;
      const barH = Math.max(2 * dpr, val * (h * 0.84));
      const x = i * (barW + gap);
      const played = (i / n) <= progressRatio;
      ctx.fillStyle = played ? track.color : 'rgba(100, 116, 139, 0.35)';
      ctx.fillRect(x, midY - barH / 2, barW, barH);
    }

    // Playhead line
    const px = Math.max(0, Math.min(w - 1, progressRatio * w));
    ctx.fillStyle = 'rgba(255, 255, 255, 0.9)';
    ctx.fillRect(px, 0, Math.max(1.5, dpr), h);
  }

  function drawAllWaveforms(currentTime) {
    const ratio = state.duration > 0 ? Math.max(0, Math.min(1, currentTime / state.duration)) : 0;
    state.tracks.forEach((t) => drawTrackWaveform(t, ratio));
  }

  function updateGlobalTimelineUI(currentTime) {
    const ratio = state.duration > 0 ? Math.max(0, Math.min(1, currentTime / state.duration)) : 0;
    const pct = `${ratio * 100}%`;
    $('globalProgressFill').style.width = pct;
    $('globalPlayhead').style.left = pct;
    $('timeCurrent').textContent = fmtTime(currentTime);
  }

  function startSyncLoop() {
    if (state.rafId) cancelAnimationFrame(state.rafId);
    const tick = () => {
      if (!state.isPlaying || state.tracks.length === 0) return;
      const master = state.tracks[0].audio;
      const t = master.currentTime;

      // Gently re-sync any drifted follower track (> 45ms)
      for (let i = 1; i < state.tracks.length; i++) {
        const follower = state.tracks[i].audio;
        if (!follower.seeking && Math.abs(follower.currentTime - t) > 0.045) {
          follower.currentTime = t;
        }
      }

      updateGlobalTimelineUI(t);
      drawAllWaveforms(t);
      state.rafId = requestAnimationFrame(tick);
    };
    state.rafId = requestAnimationFrame(tick);
  }

  async function togglePlayPause() {
    if (state.tracks.length === 0) return;
    if (state.isPlaying) {
      pausePlayback();
    } else {
      await startPlayback();
    }
  }

  async function startPlayback() {
    if (state.tracks.length === 0) return;
    const syncTime = state.tracks[0].audio.currentTime || 0;
    state.tracks.forEach((t) => {
      if (Math.abs(t.audio.currentTime - syncTime) > 0.02) {
        t.audio.currentTime = syncTime;
      }
      t.audio.loop = state.loop;
    });
    applyMixGains();

    try {
      await Promise.all(state.tracks.map((t) => t.audio.play()));
      state.isPlaying = true;
      $('iconPlay').classList.add('hidden');
      $('iconPause').classList.remove('hidden');
      startSyncLoop();
    } catch (err) {
      console.warn('Playback blocked or still buffering:', err);
      showAlert('Browser membutuhkan interaksi user atau buffer audio belum siap. Coba klik Play lagi.', 'info');
    }
  }

  function pausePlayback() {
    state.isPlaying = false;
    if (state.rafId) {
      cancelAnimationFrame(state.rafId);
      state.rafId = null;
    }
    state.tracks.forEach((t) => t.audio.pause());
    $('iconPlay').classList.remove('hidden');
    $('iconPause').classList.add('hidden');
  }

  function stopPlayback() {
    pausePlayback();
    seekAll(0);
  }

  function seekAll(targetSec) {
    if (state.tracks.length === 0) return;
    const clamped = Math.max(0, Math.min(state.duration || 0, targetSec));
    state.tracks.forEach((t) => {
      try {
        t.audio.currentTime = clamped;
      } catch {}
    });
    updateGlobalTimelineUI(clamped);
    drawAllWaveforms(clamped);
  }

  function setupTransportControls() {
    $('btnPlayPause').addEventListener('click', togglePlayPause);
    $('btnRestart').addEventListener('click', () => seekAll(0));
    $('btnStop').addEventListener('click', stopPlayback);

    $('btnLoop').addEventListener('click', () => {
      state.loop = !state.loop;
      state.tracks.forEach((t) => (t.audio.loop = state.loop));
      $('btnLoop').className = state.loop
        ? 'w-9 h-9 rounded-xl bg-sky-500/20 border border-sky-500/50 flex items-center justify-center text-sky-300 transition cursor-pointer'
        : 'w-9 h-9 rounded-xl bg-surface hover:bg-surfaceHover border border-borderDark flex items-center justify-center text-slate-400 hover:text-white transition cursor-pointer';
    });

    $('btnResetMix').addEventListener('click', () => {
      state.tracks.forEach((t) => {
        t.muted = false;
        t.solo = false;
      });
      applyMixGains();
    });

    $('masterVolume').addEventListener('input', (e) => {
      state.masterVolume = parseFloat(e.target.value);
      $('masterVolumeLabel').textContent = `${Math.round(state.masterVolume * 100)}%`;
      applyMixGains();
    });

    const timeline = $('globalTimeline');
    const seekTimeline = (ev) => {
      const rect = timeline.getBoundingClientRect();
      const ratio = Math.max(0, Math.min(1, (ev.clientX - rect.left) / rect.width));
      seekAll(ratio * state.duration);
    };
    timeline.addEventListener('pointerdown', (ev) => {
      state.isSeeking = true;
      timeline.setPointerCapture(ev.pointerId);
      seekTimeline(ev);
    });
    timeline.addEventListener('pointermove', (ev) => {
      if (state.isSeeking) seekTimeline(ev);
    });
    timeline.addEventListener('pointerup', () => {
      state.isSeeking = false;
    });

    // Keyboard shortcuts
    window.addEventListener('keydown', (e) => {
      if (['INPUT', 'SELECT', 'TEXTAREA'].includes(document.activeElement?.tagName)) return;
      if (state.tracks.length === 0) return;

      if (e.code === 'Space') {
        e.preventDefault();
        togglePlayPause();
      } else if (e.code === 'KeyR') {
        seekAll(0);
      } else if (e.code === 'ArrowRight') {
        seekAll((state.tracks[0]?.audio.currentTime || 0) + 5);
      } else if (e.code === 'ArrowLeft') {
        seekAll((state.tracks[0]?.audio.currentTime || 0) - 5);
      }
    });

    window.addEventListener('resize', () => {
      if (state.tracks.length > 0) {
        drawAllWaveforms(state.tracks[0].audio.currentTime || 0);
      }
    });
  }

  // ---------- History ----------
  async function refreshHistory() {
    try {
      const res = await fetch('/api/jobs');
      if (!res.ok) return;
      const jobs = (await res.json()).filter((j) => j.status === 'done');
      if (jobs.length === 0) {
        $('historySection').classList.add('hidden');
        return;
      }
      $('historySection').classList.remove('hidden');
      const list = $('historyList');
      list.innerHTML = '';
      jobs.forEach((job) => {
        const card = document.createElement('button');
        card.type = 'button';
        card.className = 'text-left p-3.5 rounded-xl bg-obsidian/60 border border-borderDark hover:border-sky-500/50 transition cursor-pointer';
        card.innerHTML = `
          <div class="flex items-center justify-between gap-2">
            <span class="text-xs font-semibold text-white truncate">${job.filename}</span>
            <span class="text-[10px] font-mono px-1.5 py-0.5 rounded bg-sky-500/15 text-sky-300 shrink-0">${shortModeLabel(job.mode)}</span>
          </div>
          <p class="text-[11px] font-mono text-slate-400 mt-1">${fmtTime(job.duration)} • ${job.output_format.toUpperCase()} • ${job.device_used?.toUpperCase() || 'CPU'}</p>
        `;
        card.addEventListener('click', () => loadJobIntoMixer(job));
        list.appendChild(card);
      });
    } catch {}
  }

  // ---------- Modals & Init ----------
  function setupModals() {
    $('btnCloseAlert').addEventListener('click', hideAlert);
    $('btnHardwareModal').addEventListener('click', () => {
      $('hardwareModal').classList.remove('hidden');
      loadSystemInfo();
    });
    $('btnCloseHwModal').addEventListener('click', () => $('hardwareModal').classList.add('hidden'));
    $('hardwareModal').addEventListener('click', (e) => {
      if (e.target === $('hardwareModal')) $('hardwareModal').classList.add('hidden');
    });
    $('btnRefreshHw').addEventListener('click', loadSystemInfo);
  }

  function init() {
    setupUpload();
    setupConfigControls();
    setupTransportControls();
    setupModals();
    loadSystemInfo();
    refreshHistory();
  }

  document.addEventListener('DOMContentLoaded', init);
})();
