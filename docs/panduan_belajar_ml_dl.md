# Panduan Belajar: Enterprise Real-Time Fraud Detection (ML + DL Hybrid)

Selamat! Kamu kini memiliki proyek AI **standar industri nyata** yang terinspirasi dari sistem deteksi penipuan di perusahaan raksasa seperti **Stripe Radar, PayPal, GoPay/GoTo, Grab, ShopeePay, dan Bank Digital**.

Seluruh kode sumber dilengkapi **dokumentasi lengkap Bahasa Indonesia**, analogi sederhana, dan catatan dimensi tensor (`# Shape: [B, T, D]`).

---

## 1. Gambaran Besar Arsitektur (End-to-End)

```mermaid
flowchart LR
    A["Transaksi Masuk (Mobile / Web)"] --> B["Feature Engineering (data_pipeline.py)"]
    B --> C["LightGBM (Microsoft)"]
    B --> D["XGBoost"]
    B --> E["PyTorch FT-Transformer (Self-Attention)"]
    C --> F["Hybrid Ensemble (ML + DL)"]
    D --> F
    E --> F
    F --> G{"Keputusan Bisnis"}
    G --> H["APPROVE"]
    G --> I["CHALLENGE_OTP"]
    G --> J["BLOCK_TRANSACTION"]
    C -.-> K["TreeSHAP XAI"]
    E -.-> L["Attention Map XAI"]
    F --> M["FastAPI Microservice"]
```

---

## 2. Urutan Belajar Terbaik (Dari Mudah → Mahir)

| Tahap | File | Konsep Penting yang Dipelajari |
| :---: | :--- | :--- |
| **1** | [`src/data_pipeline.py`](../src/data_pipeline.py) | *Class Imbalance* (6,62% fraud), *Domain Feature Engineering* (`amount_to_avg_ratio`, `hour_sin`/`hour_cos`, `combined_cyber_risk`), *Stratified Split*, pencegahan *Data Leakage*, dan `<UNK>` untuk kategori baru di produksi. |
| **2** | [`src/ml_gbdt_pipeline.py`](../src/ml_gbdt_pipeline.py) | **Modern Machine Learning**: cara kerja *Boosting* di `LightGBM` & `XGBoost`, `scale_pos_weight`, *Early Stopping*, serta **Exact TreeSHAP** (`pred_contrib=True`) untuk audit regulator. |
| **3** | [`src/dl_ft_transformer.py`](../src/dl_ft_transformer.py) | **Modern Deep Learning**: **FT-Transformer** di PyTorch 2.x — `FeatureTokenizer`, token `[CLS]`, *Pre-Norm Multi-Head Self-Attention*, *Residual Connection*, `BCEWithLogitsLoss`, `AdamW`, `CosineAnnealingLR`, *Gradient Clipping*, dan *Attention Map XAI*. |
| **4** | [`src/hybrid_ensemble.py`](../src/hybrid_ensemble.py) | **Hybrid Ensemble & Bisnis**: menggabungkan prediksi ML + DL, optimasi bobot di data validasi (`val`), menerjemahkan skor menjadi `APPROVE` / `CHALLENGE_OTP` / `BLOCK_TRANSACTION`, metrik *Net Fraud Loss Saved (IDR)*, serta `save`/`load`. |
| **5** | [`src/production_api.py`](../src/production_api.py) | **Production Serving**: REST API `FastAPI` + validasi ketat `Pydantic v2` (`/health`, `/v1/metrics`, `/v1/predict-fraud`) dengan *Singleton Model Loading* agar latensi rendah. |
| **6** | [`run_demo.py`](../run_demo.py) | Orkestrasi penuh end-to-end dan simulasi 3 transaksi real-time lengkap dengan output **Dual Explainable AI**. |
| **7** | [`tests/test_pipeline_and_api.py`](../tests/test_pipeline_and_api.py) | Automated testing (`pytest`) standar software engineering untuk ML/DL dan REST API. |

---

## 3. Hasil Benchmark Nyata (Test Set: 1.800 Transaksi, 119 Fraud)

Semua model dievaluasi secara jujur pada **data ujian (`test set`)** yang belum pernah dilihat saat training maupun saat penentuan threshold:

| Model | Threshold | ROC-AUC | PR-AUC | F1-Score | Precision | Recall | Net Saved (IDR) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LightGBM (Modern ML)** | 0.650 | 0.9586 | 0.8890 | **0.8571** | 0.9143 | **0.8067** | **Rp 148.389.544** |
| **XGBoost (Modern ML)** | 0.660 | 0.9532 | 0.8766 | 0.8520 | 0.9135 | 0.7983 | Rp 147.587.756 |
| **FT-Transformer (PyTorch DL)** | 0.410 | **0.9722** | **0.8933** | 0.8297 | 0.8636 | 0.7983 | Rp 147.652.376 |
| **Hybrid Ensemble (ML + DL)** | 0.620 | 0.9655 | 0.8926 | 0.8519 | **0.9485** | 0.7731 | Rp 142.470.121 |

> [!TIP]
> **Mengapa hasil ini menarik untuk dipelajari?**
> - **FT-Transformer (PyTorch DL)** unggul pada **ROC-AUC (0.9722)** dan **PR-AUC (0.8933)** karena mekanisme *Self-Attention*-nya sangat baik dalam menangkap interaksi halus antar banyak fitur sekaligus.
> - **LightGBM (Modern ML)** unggul pada **F1-Score (0.8571)** dan **Net Saved (Rp 148,39 juta)**.
> - **Hybrid Ensemble (ML + DL)** menghasilkan **Precision tertinggi (94,85%)**, artinya paling jarang "salah blokir" transaksi nasabah asli (*False Positive* sangat rendah)!

---

## 4. Perbandingan Cepat: ML (GBDT) vs DL (FT-Transformer)

```mermaid
flowchart TD
    Q["Tipe Pola Data?"] --> A["Aturan Ambang Tajam (mis. tx_count >= 5)"]
    Q --> B["Interaksi Halus Multi-Fitur (mis. rasio x IP x HP x jam)"]
    A --> C["LightGBM & XGBoost (Unggul & Super Cepat)"]
    B --> D["PyTorch FT-Transformer (Self-Attention)"]
    C --> E["Hybrid Ensemble: Terbaik dari Dua Dunia!"]
    D --> E
```

---

## 5. Cara Menjalankan & Bereksperimen

```bash
# 1. Jalankan demo lengkap (training + benchmark + simpan artefak + simulasi XAI)
.venv/bin/python run_demo.py

# 2. Jalankan pengujian otomatis (pytest)
.venv/bin/pytest -v tests/test_pipeline_and_api.py

# 3. Jalankan server API FastAPI
.venv/bin/uvicorn src.production_api:app --host 0.0.0.0 --port 8000 --reload
```

### Ide Eksperimen Mandiri untuk Belajar
1. Ubah `d_model=48` menjadi `d_model=64` dan `n_layers=2` menjadi `n_layers=3` di [`src/hybrid_ensemble.py`](../src/hybrid_ensemble.py) — apakah `FT-Transformer` semakin akurat atau justru mulai *overfitting*?
2. Tambahkan 1 fitur bisnis baru di `engineer_domain_features()` di [`src/data_pipeline.py`](../src/data_pipeline.py), misalnya `is_new_account = (account_age_days < 30).astype(float)`, lalu lihat apakah bobot `SHAP`-nya masuk Top 4!
3. Ubah nilai `tx` di [`run_demo.py`](../run_demo.py) (misalnya menurunkan `ip_risk_score` pada Skenario 2) dan amati kapan keputusan AI berpindah dari `BLOCK_TRANSACTION` → `CHALLENGE_OTP` → `APPROVE`.
