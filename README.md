# Enterprise Real-Time Fraud Detection System (ML + DL Hybrid) — Full Pre-Executed Notebooks

Sistem **Deteksi Penipuan Transaksi Fintech Real-Time** berbasis arsitektur nyata yang dipakai oleh perusahaan teknologi & keuangan besar (seperti **Stripe Radar, PayPal, GoPay/GoTo, Grab, ShopeePay, dan Bank Digital**).

Seluruh proyek kini disajikan dalam **5 Jupyter Notebook (`.ipynb`) berurutan yang sudah dieksekusi (*pre-executed*)**, lengkap dengan **dokumentasi Bahasa Indonesia, output tabel, dimensi tensor, grafik `matplotlib`, TreeSHAP, Self-Attention Map, dan respons JSON FastAPI** — bisa langsung dipelajari langsung dari GitHub tanpa perlu install apa pun dulu!

---

## Arsitektur Sistem

```mermaid
flowchart LR
    A["01 Data Pipeline & Feature Engineering"] --> B["02 LightGBM & XGBoost (ML + TreeSHAP)"]
    A --> C["03 PyTorch FT-Transformer (DL + Attention)"]
    B --> D["04 Hybrid Ensemble & Evaluasi Bisnis"]
    C --> D
    D --> E["05 Production FastAPI & Automated QA"]
```

---

## Daftar 5 Notebook Berurutan (Klik untuk Belajar Langsung!)

| No | Notebook | Isi Utama & Output yang Sudah Tersedia |
| :-: | :--- | :--- |
| **1** | [`01_Data_Pipeline_dan_Feature_Engineering.ipynb`](01_Data_Pipeline_dan_Feature_Engineering.ipynb) | Simulasi 12.000 transaksi Fintech, *Class Imbalance* (grafik), *Domain Feature Engineering*, visualisasi lingkaran jam `sin`/`cos`, *Stratified Split*, bebas *Data Leakage*, dan uji kategori baru `<UNK>`. |
| **2** | [`02_Modern_Machine_Learning_LightGBM_dan_XGBoost.ipynb`](02_Modern_Machine_Learning_LightGBM_dan_XGBoost.ipynb) | `scale_pos_weight`, training `LightGBM` & `XGBoost` dengan *Early Stopping*, grafik *Feature Importance*, dan pembedahan **Exact TreeSHAP** (`base + sum(SHAP) = logit`) + grafik kontribusi fitur. |
| **3** | [`03_Modern_Deep_Learning_PyTorch_FT_Transformer.ipynb`](03_Modern_Deep_Learning_PyTorch_FT_Transformer.ipynb) | Pembedahan tensor **FT-Transformer** (`FeatureTokenizer` → `[4, 18, 48]`, *Pre-Norm Self-Attention*, `[CLS]`), resep training modern (`AdamW`, `CosineAnnealingLR`, `BCEWithLogitsLoss`), grafik kurva belajar, dan **Self-Attention Map XAI**. |
| **4** | [`04_Hybrid_Ensemble_dan_Evaluasi_Bisnis.ipynb`](04_Hybrid_Ensemble_dan_Evaluasi_Bisnis.ipynb) | Korelasi keberagaman model (scatter plot), optimasi bobot & 3 threshold bisnis di `val`, **kurva ROC & Precision-Recall**, dampak Rupiah terselamatkan, dan simulasi 3 transaksi real-time (`APPROVE`, `CHALLENGE_OTP`, `BLOCK_TRANSACTION`) + **Dual XAI**. |
| **5** | [`05_Production_FastAPI_dan_Automated_Testing.ipynb`](05_Production_FastAPI_dan_Automated_Testing.ipynb) | Validasi `Pydantic v2`, endpoint `FastAPI` (`/health`, `/v1/metrics`, `/v1/predict-fraud`), simulasi pemanggilan HTTP via `TestClient` (JSON lengkap), dan **Automated QA Suite (4/4 PASS)**. |

---

## Hasil Benchmark Terbaru (Test Set: 1.800 Transaksi, 119 Fraud)

| Model | Threshold | ROC-AUC | PR-AUC | F1-Score | Precision | Recall | Net Saved (IDR) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LightGBM (Modern ML)** | 0.650 | 0.9586 | 0.8890 | 0.8571 | 0.9143 | **0.8067** | **Rp 148.389.544** |
| **XGBoost (Modern ML)** | 0.660 | 0.9532 | 0.8766 | 0.8520 | 0.9135 | 0.7983 | Rp 147.587.756 |
| **FT-Transformer (PyTorch DL)** | 0.830 | **0.9681** | 0.8897 | 0.8505 | 0.9579 | 0.7647 | Rp 140.759.976 |
| **Hybrid Ensemble (ML + DL)** | 0.730 | 0.9659 | **0.8925** | **0.8664** | **0.9592** | 0.7899 | Rp 147.235.305 |

> **`Hybrid Ensemble (ML + DL)`** unggul di **PR-AUC (`0.8925`)**, **F1-Score (`0.8664`)**, dan **Precision (`95,92%`)** — paling efektif menangkap fraud dengan salah blokir paling minim!

Untuk panduan belajar mendalam dan ide eksperimen mandiri, baca [Panduan Belajar Lengkap](docs/panduan_belajar_ml_dl.md).

---

## Cara Menjalankan Ulang di Komputer Sendiri

```bash
# 1. Pasang dependensi (CPU PyTorch agar ringan & cepat)
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt

# 2. Jalankan notebook secara berurutan di VS Code / Jupyter Lab:
#    01 -> 02 -> 03 -> 04 -> 05
```

---

## Kamus Istilah Penting

| Istilah | Arti Sederhana |
| :--- | :--- |
| **Data Leakage** | Kesalahan fatal saat data ujian ikut "mengintip" ke proses training (misal `fit` scaler di seluruh data). |
| **Class Imbalance** | Jumlah transaksi fraud sangat sedikit (~6,6%) dibanding transaksi normal (~93,4%). |
| **PR-AUC** | Metrik terbaik untuk data timpang (lebih jujur daripada akurasi biasa). |
| **ROC-AUC** | Seberapa baik model membedakan transaksi fraud dari normal di semua ambang batas. |
| **GBDT (LightGBM / XGBoost)** | Kumpulan banyak pohon keputusan yang saling belajar memperbaiki kesalahan pohon sebelumnya. |
| **FT-Transformer** | Arsitektur Transformer (seperti di ChatGPT) yang diadaptasi untuk data tabel perusahaan. |
| **TreeSHAP / Attention Map** | Teknik *Explainable AI (XAI)* agar perusahaan & regulator bisa memahami alasan keputusan AI. |
| **Hybrid Ensemble** | Menggabungkan prediksi beberapa model berbeda agar lebih akurat & stabil daripada 1 model saja. |
