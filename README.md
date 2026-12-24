# StemLab — Local Audio Stem Separator

Aplikasi web lokal (`http://localhost:8000`) untuk memisahkan satu file musik (`.mp3`, `.wav`, `.flac`, `.m4a`) menjadi beberapa track audio terpisah menggunakan **Demucs HT** (`htdemucs` & `htdemucs_6s`). Dirancang **lintas platform** (**Windows, macOS, Linux**) dengan deteksi akselerasi GPU otomatis (**NVIDIA CUDA**, **Intel Arc XPU**, **Apple Silicon MPS**, dan fallback otomatis ke **CPU**).

## Fitur Utama
- **Mode Pemisahan Lengkap**:
  - **2 Stem**: Vocals + Instrumental
  - **4 Stem**: Vocals, Drums, Bass, Other
  - **6 Stem**: Vocals, Drums, Bass, Guitar, Piano, Other (`htdemucs_6s` — cepat)
  - **6 Stem Ultra (`BS-RoFormer-SW`)**: Vocals, Drums, Bass, Guitar, Piano, Other — pemisahan **gitar & piano jauh lebih tajam** (model ONNX ~336 MB, diakselerasi **OpenVINO GPU** di Intel Arc iGPU dengan `CACHE_DIR` lokal, serta fallback otomatis CUDA/CoreML/CPU).
- **Format Input**: `.mp3`, `.wav`, `.flac`, `.m4a`
- **Format Output**: `.wav` (16-bit lossless) atau `.mp3` (320 kbps)
- **Multi-GPU & Fallback Otomatis**:
  - Prioritas otomatis: **NVIDIA CUDA** → **Intel Arc XPU** → **Apple Silicon MPS** → **CPU**.
  - Fallback otomatis ke **CPU** jika akselerasi GPU tidak tersedia atau gagal saat inferensi.
  - Diagnostik opsional untuk **OpenVINO** (CPU/GPU/NPU) dan **ONNX Runtime DirectML** (Windows).
- **Hemat RAM**: Pemrosesan menggunakan *segment/chunking* (default 7 detik) dan *outer window chunking* untuk lagu berdurasi panjang (> 5 menit), lengkap dengan pembersihan memori otomatis.
- **Progress Real-time (SSE)**: Tahapan `Loading Model` → `Processing Audio` → `Exporting Stems` → `Done`.
- **Multi-Track Player Interaktif**: Sinkronisasi Play/Pause/Seek di semua stem sekaligus, waveform interaktif per track, volume per stem, Mute (`M`), Solo (`S`), master volume, loop, keyboard shortcut (`Space`, `←/→`, `R`), download per stem, dan **Download All (.zip)**.

## Struktur Proyek
```text
stem-separator/
├── backend/
│   ├── config.py          # Konfigurasi direktori, mode stem, default chunking
│   ├── hardware.py        # Deteksi FFmpeg, CUDA, Intel XPU, Apple MPS, OpenVINO, DirectML
│   ├── audio_utils.py     # Decode audio, ekspor WAV/MP3 320kbps, waveform peaks
│   ├── engine.py          # Engine Demucs dengan GPU -> CPU fallback & chunking
│   ├── roformer_engine.py # Engine BS-RoFormer-SW 6-stem (OpenVINO GPU / CUDA / CoreML / CPU)
│   ├── jobs.py            # Antrean job background, SSE progress, arsip ZIP
│   └── main.py            # FastAPI server & API endpoints
├── frontend/
│   ├── index.html         # UI dark mode (Tailwind CSS)
│   └── app.js             # Upload, SSE progress, synchronized multi-track player
├── models/                # Cache model AI lokal (tidak di-commit ke Git)
├── uploads/               # File audio yang diunggah (sementara per job)
├── outputs/               # Hasil pemisahan & file ZIP (sementara per job)
├── setup.py               # Installer otomatis lintas OS & GPU
├── requirements.txt       # Dependensi inti lintas platform
├── requirements-intel-arc.txt  # Tambahan opsional Intel Arc / Windows DirectML & OpenVINO
├── start.bat              # Launcher otomatis untuk Windows
├── start.sh               # Launcher otomatis untuk macOS / Linux
└── README.md
```

## Instalasi & Menjalankan di Perangkat Mana Pun

### 1. Clone Repository
```bash
git clone https://github.com/akhdansubagja/stem-separator.git
cd stem-separator
```

### 2. Jalankan Launcher Otomatis
- **Windows** (double-click atau jalankan di PowerShell/CMD):
  ```powershell
  .\start.bat
  ```
- **macOS / Linux**:
  ```bash
  chmod +x start.sh
  ./start.sh
  ```

Saat pertama kali dijalankan, `setup.py` akan otomatis membuat virtual environment `.venv`, mendeteksi GPU yang tersedia, menginstal build **PyTorch** yang sesuai (`cu128` untuk NVIDIA, `xpu` untuk Intel Arc, default untuk Apple MPS, atau `cpu`), lalu membuka `http://localhost:8000`.

### 3. Instalasi Manual dengan Pilihan Backend
```bash
# Deteksi otomatis
python setup.py

# Atau paksa backend tertentu:
python setup.py --backend cuda   # NVIDIA GPU
python setup.py --backend xpu    # Intel Arc GPU
python setup.py --backend mps    # Apple Silicon (M1-M4)
python setup.py --backend cpu    # CPU only

# Lihat perintah tanpa menjalankan:
python setup.py --dry-run
```

> **Catatan pindah perangkat:** Jangan meng-copy folder `.venv/` antar komputer/OS. Cukup clone repo (atau copy folder proyek tanpa `.venv/`, `uploads/`, `outputs/`) lalu jalankan `start.bat` / `./start.sh`. Folder `models/` boleh ikut di-copy jika ingin menghindari download ulang bobot model.

## Pengecekan FFmpeg
Aplikasi mendeteksi FFmpeg secara otomatis dengan urutan:
1. `ffmpeg` di system `PATH`.
2. Binary static FFmpeg bawaan paket `imageio-ffmpeg` di dalam `.venv` (otomatis terpasang).

Jika ingin memasang FFmpeg secara global (opsional):
- **Windows**: `winget install Gyan.FFmpeg`
- **macOS**: `brew install ffmpeg`
- **Linux (Debian/Ubuntu)**: `sudo apt install ffmpeg`

## Cara Memastikan Akselerasi GPU Aktif
1. **Di terminal saat server menyala**, periksa banner diagnostik (`Backend Aktif: NVIDIA CUDA / Intel Arc iGPU — XPU / Apple Silicon MPS / CPU`).
2. **Di UI web**, lihat indikator status di pojok kanan atas header (titik hijau menandakan GPU aktif) atau klik badge tersebut untuk membuka modal diagnostik lengkap.
3. **Via API**: buka `http://localhost:8000/api/system` dan cek nilai `recommended_device`.
4. **Saat memproses audio**, badge hasil pada Multi-Track Player menampilkan perangkat yang benar-benar digunakan (`NVIDIA CUDA`, `Intel Arc XPU`, `Apple MPS`, atau `CPU`).

## Troubleshooting
- **Unduhan model pertama kali macet di Windows**: proyek sudah mengaktifkan `HF_HUB_DISABLE_XET=1` secara default di `backend/config.py`, `start.bat`, dan `start.sh` untuk menghindari *hang* `hf_xet` pada Windows.
- **Mode `6 Stem Ultra` (`BS-RoFormer-SW`)**:
  - Pada Intel Arc iGPU, backend otomatis memakai **OpenVINO GPU dengan presisi FP32** (`INFERENCE_PRECISION_HINT="f32"`), bukan DirectML (karena DirectML mengalami *drift* numerik *cosine* ~0.89) dan bukan FP16 (karena musik mastered yang keras dapat mengalami *overflow* FP16 → `NaN` / hening). Dengan FP32, akurasi *cosine* = **1.000000** pada kecepatan **~2.9 detik per chunk 4 detik**, lengkap dengan deteksi otomatis `NaN/Inf` → fallback ke CPU.
  - Kompilasi pertama kali OpenVINO GPU memakan waktu ~35–45 detik lalu di-cache di `models/openvino_cache_f32/` sehingga proses berikutnya jauh lebih cepat.
- **Mode 6 stem (`htdemucs_6s`) vs 2/4 stem (`htdemucs`)**: bobot model diunduh otomatis saat pertama kali dipakai ke folder `models/`. Setelah itu proses berjalan offline.

## Rencana Pengembangan Selanjutnya
Lihat [ROADMAP.md](ROADMAP.md) untuk rencana optimasi kualitas (kontrol `overlap` 50%/75%, `shifts`, `htdemucs_ft`, *ensemble blending* `BS-RoFormer-SW` + `HTDemucs-6s`, serta pipeline model spesialis `Mel-Band RoFormer` / `SCNet XL`).
