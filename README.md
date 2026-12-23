# Enterprise Real-Time Fraud Detection System (ML + DL Hybrid)

Sistem **Deteksi Penipuan Transaksi Fintech Real-Time** berbasis arsitektur nyata yang dipakai oleh perusahaan teknologi & keuangan besar (seperti **Stripe Radar, PayPal, GoPay/GoTo, Grab, ShopeePay, dan Bank Digital**).

Project ini ditulis khusus untuk **belajar dari kode produksi nyata menjadi sederhana dan mudah dimengerti**, lengkap dengan dokumentasi Bahasa Indonesia di setiap file, analogi dunia nyata, dan catatan dimensi tensor (`# Shape: [B, T, D]`).

---

## Arsitektur Sistem

```mermaid
flowchart LR
    A["Transaksi Masuk (HP / Web)"] --> B["Feature Engineering (data_pipeline.py)"]
    B --> C["LightGBM (Microsoft)"]
    B --> D["XGBoost"]
    B --> E["PyTorch FT-Transformer (Self-Attention)"]
    C --> F["Hybrid Ensemble (ml + dl blend)"]
    D --> F
    E --> F
    F --> G{"Keputusan Bisnis"}
    G --> H["APPROVE"]
    G --> I["CHALLENGE_OTP"]
    G --> J["BLOCK_TRANSACTION"]
    C -.-> K["TreeSHAP XAI"]
    E -.-> L["Attention Map XAI"]
    F --> M["FastAPI Microservice (/v1/predict-fraud)"]
```

---

## Urutan Belajar yang Disarankan (Dari Mudah ke Mahir)

1. **[`src/data_pipeline.py`](src/data_pipeline.py)** — Belajar simulasi data transaksi timpang (*Class Imbalance*), *Domain Feature Engineering* (rasio lonjakan, `hour_sin`/`hour_cos`), *Stratified Split*, dan pencegahan *Data Leakage* + kategori `<UNK>`.
2. **[`src/ml_gbdt_pipeline.py`](src/ml_gbdt_pipeline.py)** — **Pilar 1 (Modern Machine Learning)**: `LightGBM` & `XGBoost` dengan *Early Stopping*, penyeimbang bobot `scale_pos_weight`, dan **Exact TreeSHAP** (`pred_contrib=True`).
3. **[`src/dl_ft_transformer.py`](src/dl_ft_transformer.py)** — **Pilar 2 (Modern Deep Learning)**: Implementasi **FT-Transformer** di PyTorch 2.x (`FeatureTokenizer`, `[CLS]` token, *Pre-Norm Multi-Head Self-Attention*, *Residual Connection*, `AdamW`, `CosineAnnealingLR`, dan *Attention Map XAI*).
4. **[`src/hybrid_ensemble.py`](src/hybrid_ensemble.py)** — **Pilar 3 (Hybrid Ensemble)**: Menggabungkan ML + DL, optimasi bobot & threshold di data validasi, metrik bisnis (*Net Fraud Loss Saved IDR*), serta penyimpanan model (`ft_transformer.pt` & `hybrid_pipeline.joblib`).
5. **[`src/production_api.py`](src/production_api.py)** — **Pilar 4 (Production Serving)**: REST API modern memakai **FastAPI** + validasi **Pydantic v2** (`/health`, `/v1/metrics`, `/v1/predict-fraud`).
6. **[`run_demo.py`](run_demo.py)** — Menjalankan seluruh alur end-to-end & simulasi 3 transaksi real-time.
7. **[`tests/test_pipeline_and_api.py`](tests/test_pipeline_and_api.py)** — Pengujian otomatis (`pytest`) standar software engineering.

---

## Cara Menjalankan Project

### 1. Jalankan Demo Lengkap (Training + Benchmark + Simpan Artefak + Simulasi XAI)
```bash
.venv/bin/python run_demo.py
```

### 2. Jalankan Pengujian Otomatis (`pytest`)
```bash
.venv/bin/pytest -v tests/test_pipeline_and_api.py
```

### 3. Jalankan Production API Server (`FastAPI`)
```bash
.venv/bin/uvicorn src.production_api:app --host 0.0.0.0 --port 8000 --reload
```
Lalu buka dokumentasi interaktif Swagger UI di `http://localhost:8000/docs`.

---

## Hasil Benchmark (Test Set: 1.800 Transaksi, 119 Fraud)

| Model | Threshold | ROC-AUC | PR-AUC | F1-Score | Precision | Recall | Net Saved (IDR) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LightGBM (Modern ML)** | 0.650 | 0.9586 | 0.8890 | **0.8571** | 0.9143 | **0.8067** | **Rp 148.389.544** |
| **XGBoost (Modern ML)** | 0.660 | 0.9532 | 0.8766 | 0.8520 | 0.9135 | 0.7983 | Rp 147.587.756 |
| **FT-Transformer (PyTorch DL)** | 0.410 | **0.9722** | **0.8933** | 0.8297 | 0.8636 | 0.7983 | Rp 147.652.376 |
| **Hybrid Ensemble (ML + DL)** | 0.620 | 0.9655 | 0.8926 | 0.8519 | **0.9485** | 0.7731 | Rp 142.470.121 |

Untuk pembahasan lengkap, diagram perbandingan, dan ide eksperimen mandiri, buka [Panduan Belajar Lengkap](docs/panduan_belajar_ml_dl.md).

---

## Kamus Istilah Penting

| Istilah | Arti Sederhana |
| :--- | :--- |
| **Data Leakage** | Kesalahan fatal saat data ujian ikut "mengintip" ke proses training (misal `fit` scaler di seluruh data). |
| **Class Imbalance** | Jumlah transaksi fraud sangat sedikit (~5%) dibanding transaksi normal (~95%). |
| **PR-AUC** | Metrik terbaik untuk data timpang (lebih jujur daripada akurasi biasa). |
| **ROC-AUC** | Seberapa baik model membedakan transaksi fraud dari normal di semua ambang batas. |
| **GBDT (LightGBM / XGBoost)** | Kumpulan banyak pohon keputusan yang saling belajar memperbaiki kesalahan pohon sebelumnya. |
| **FT-Transformer** | Arsitektur Transformer (seperti di ChatGPT) yang diadaptasi untuk data tabel perusahaan. |
| **TreeSHAP / Attention Map** | Teknik *Explainable AI (XAI)* agar perusahaan & regulator bisa memahami alasan keputusan AI. |
| **Hybrid Ensemble** | Menggabungkan prediksi beberapa model berbeda agar lebih akurat & stabil daripada 1 model saja. |
