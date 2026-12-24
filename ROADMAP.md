# Roadmap Optimasi Kualitas — StemLab

Dokumen ini berisi rencana bertahap untuk memaksimalkan kualitas pemisahan audio (khususnya **piano, gitar, vokal, dan drum**) di StemLab tanpa merusak kecepatan maupun kompatibilitas lintas platform (**Windows / macOS / Linux** — CUDA, Intel Arc XPU / OpenVINO, Apple MPS, CPU).

> Status saat ini (`main`):
> - Mode `2 Stem` & `4 Stem` (`htdemucs`) dan `6 Stem` (`htdemucs_6s`) berjalan via PyTorch (`CUDA` / `Intel Arc XPU` / `MPS` / `CPU`).
> - Mode **`6 Stem Ultra` (`BS-RoFormer-SW`)** berjalan via ONNX + **OpenVINO GPU FP32** (Intel Arc, *cosine parity* `1.000000`, `NaN/Inf` guard, cache `models/openvino_cache_f32/`).

---

## Fase 1 — Optimasi Instan Tanpa Download Model Baru
Target: mengurangi *bleed* & artefak tepi dengan perubahan kode minimal.

1. **Kontrol `Overlap` untuk `BS-RoFormer-SW` (25% / 50% / 75%)**
   - File terkait: `backend/config.py`, `backend/roformer_engine.py`, `backend/main.py`, `frontend/index.html`, `frontend/app.js`.
   - Saat ini `ROFORMER_OVERLAP = 0.25`. Dengan pilihan `0.50` atau `0.75` di *Opsi Lanjutan*, setiap bagian lagu diproses dari 2–4 posisi jendela berbeda lalu digabung dengan *overlap-add* halus (waktu proses naik ~1.5×–3×).
2. **Kontrol `Shifts` untuk `Demucs` (`1` / `2` / `4`)**
   - File terkait: `backend/engine.py`, `backend/main.py`, `frontend/index.html`.
   - *Time-equivariant averaging* untuk mode 2/4/6 stem HTDemucs.
3. **Mode `4 Stem Fine-Tuned` (`htdemucs_ft`)**
   - Sudah didukung arsitektur Demucs yang ada; tinggal menambahkan entri mode di `MODES` (`backend/config.py`). Waktu proses ~4× `htdemucs` dengan kualitas 4-stem lebih bersih.

---

## Fase 2 — Ensemble Blending (Multi-Model Fusion)
Target: meniru teknik **MVSEP Ensemble** untuk menekan artefak dan menaikkan kejernihan dari ~92% menuju kualitas lebih solid.

1. **Modul `backend/ensemble.py`**
   - Menjalankan 2+ model pada file audio yang sama secara berurutan (agar RAM 16 GB tetap aman — model pertama di-*unload* sebelum model kedua dimuat).
   - Mendukung metode blending:
     - **Weighted waveform average** (cepat, aman fase jika stem sinkron): mis. `0.85 * BS-RoFormer-SW + 0.15 * HTDemucs-6s` untuk `guitar`/`piano`.
     - **Spectral / magnitude blending** (`min_fft`, `max_fft`, atau *weighted STFT*) untuk meredam *bleed* antar instrumen *mid-range*.
   - Bobot dapat dikonfigurasi per stem (misal mengutamakan model terbaik untuk `vocals`, `drums`, `bass`, `guitar`, `piano`, `other`).
2. **Mode Baru: `6 Stem Ensemble`**
   - Menggabungkan `BS-RoFormer-SW` + `htdemucs_6s` (semua model sudah ter-cache lokal, tanpa download tambahan).
   - Menampilkan progress terintegrasi di SSE: `Pass 1/2 (BS-RoFormer-SW)` → `Pass 2/2 (HTDemucs-6s)` → `Blending Stems` → `Exporting Stems`.

---

## Fase 3 — Pipeline Spesialis Per Stem (Multi-Stage)
Target: pemisahan maksimal untuk instrumen yang paling sulit dipisahkan.

1. **Vokal Ultra-Bersih (`Mel-Band RoFormer`)**
   - Menambahkan dukungan model spesialis vokal/instrumental (mis. checkpoint `Mel-Band RoFormer` Viperx/KimberleyJensen) sebagai opsi `2 Stem Ultra` dan sebagai tahap ekstraksi vokal pada pipeline penuh.
2. **Drum Ultra-Bersih (`SCNet XL`)**
   - Opsional untuk mengekstrak drum dari mix sebelum sisa instrumen diproses lebih lanjut (dan opsi lanjutan pemisahan sub-stem drum: *kick, snare, toms, cymbals*).
3. **Re-Split Khusus Gitar & Piano (2-Tahap)**
   - Menambahkan tombol **"Pisahkan Ulang Gitar & Piano"** langsung di Multi-Track Player.
   - Alur kerja: mengambil gabungan `guitar + piano + other` (setelah `vocals`, `drums`, `bass` bersih dibuang) lalu menjalankannya lewat model spesialis **Guitar-only** / **Piano-only** (`BS-RoFormer` / `SCNet` / `Mel-Band RoFormer`).
   - Meminimalkan *bleed* karena model fokus pada 1 instrumen tanpa terganggu frekuensi vokal/drum/bass.

---

## Fase 4 — Kualitas Audio, Export, & Evaluasi Objektif
1. **Opsi Output Lossless 24-bit WAV & FLAC**
   - Pilihan `WAV 24-bit`, `FLAC`, selain `WAV 16-bit` dan `MP3 320 kbps`.
2. **Kontrol Pembersihan File Sementara (`uploads/` & `outputs/`)**
   - Opsi auto-cleanup atau tombol **"Hapus Semua Riwayat"** di UI agar penyimpanan tetap rapi.
3. **Skrip Evaluasi Objektif (`scripts/eval_sdr.py`)**
   - Mengukur skor **SDR (Signal-to-Distortion Ratio)** dan *reconstruction cosine* pada beberapa lagu uji (*validation set*) setiap kali menambah model atau mengubah parameter blending, sehingga peningkatan kualitas terbukti secara angka dan telinga.
4. **Checklist Validasi Numerik Wajib (Pelajaran dari BS-RoFormer-SW)**
   - Setiap model/backend GPU baru (terutama FP16 / OpenVINO / DirectML / CoreML) wajib lolos:
     1. Uji paritas *cosine similarity* terhadap output PyTorch referensi pada **audio sintetis dan audio mastered keras** (`rms ~ 0.3`).
     2. Pemeriksaan `np.isfinite(...)` (bebas `NaN`/`Inf`).
     3. Uji rekonstruksi *sum-of-stems vs original mix*.

---

## Urutan Prioritas Implementasi yang Disarankan
1. **Fase 1** (`Overlap` 25%/50%/75% untuk `BS-RoFormer-SW` + `Shifts` untuk Demucs + `htdemucs_ft`) — paling cepat & langsung terasa.
2. **Fase 2** (`6 Stem Ensemble`: `BS-RoFormer-SW` + `htdemucs_6s`) — lonjakan kualitas tanpa unduhan model baru.
3. **Fase 3** (`Mel-Band RoFormer` vokal + `SCNet XL` drum + Re-Split khusus Piano/Gitar) — kualitas studio maksimal.
4. **Fase 4** (FLAC/WAV 24-bit, cleanup UI, `eval_sdr.py`).
