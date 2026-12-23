# Panduan Belajar: Enterprise Real-Time Fraud Detection (ML + DL Hybrid — Full Notebooks)

Selamat! Seluruh proyek kini tersedia dalam **5 Jupyter Notebook (`.ipynb`) yang sudah dieksekusi (*pre-executed*)**, lengkap dengan **dokumentasi Bahasa Indonesia, output tabel, dimensi tensor, 8 grafik `matplotlib`, penjelasan Dual XAI (TreeSHAP & Self-Attention), dan respons JSON FastAPI**.

---

## 1. Gambaran Besar Alur Belajar

```mermaid
flowchart LR
    A["01 Data Pipeline & Feature Engineering"] --> B["02 LightGBM & XGBoost (ML)"]
    A --> C["03 PyTorch FT-Transformer (DL)"]
    B --> D["04 Hybrid Ensemble & Bisnis"]
    C --> D
    D --> E["05 FastAPI & Automated QA"]
```

---

## 2. Urutan Belajar Terbaik (Dari Mudah → Mahir)

| Tahap | Notebook | Konsep Utama yang Langsung Terlihat Outputnya |
| :---: | :--- | :--- |
| **1** | [`01_Data_Pipeline_dan_Feature_Engineering.ipynb`](../01_Data_Pipeline_dan_Feature_Engineering.ipynb) | *Class Imbalance*, grafik distribusi data, *Domain Feature Engineering* (`amount_to_avg_ratio`, `hour_sin`/`hour_cos` dengan **lingkaran jam 24-jam**), *Stratified Split*, bebas *Data Leakage*, dan uji kategori asing `<UNK>`. |
| **2** | [`02_Modern_Machine_Learning_LightGBM_dan_XGBoost.ipynb`](../02_Modern_Machine_Learning_LightGBM_dan_XGBoost.ipynb) | `scale_pos_weight`, training `LightGBM` & `XGBoost` dengan *Early Stopping*, grafik *Feature Importance*, serta pembuktian rumus **Exact TreeSHAP** (`base + sum(SHAP) = raw_log_odds`) lengkap dengan grafik waterfall/bar. |
| **3** | [`03_Modern_Deep_Learning_PyTorch_FT_Transformer.ipynb`](../03_Modern_Deep_Learning_PyTorch_FT_Transformer.ipynb) | Pembedahan tensor **FT-Transformer** (`[4, 14] + [4, 3] + [CLS] -> [4, 18, 48]`), *Pre-Norm Multi-Head Self-Attention*, `BCEWithLogitsLoss`, `AdamW`, `CosineAnnealingLR`, grafik kurva loss & validasi, serta **Self-Attention Map XAI**. |
| **4** | [`04_Hybrid_Ensemble_dan_Evaluasi_Bisnis.ipynb`](../04_Hybrid_Ensemble_dan_Evaluasi_Bisnis.ipynb) | Korelasi keberagaman model (scatter plot), optimasi bobot hybrid & 3 threshold bisnis (`APPROVE`, `CHALLENGE_OTP`, `BLOCK_TRANSACTION`), **ROC & Precision-Recall Curve**, dampak Rupiah terselamatkan, dan simulasi 3 transaksi real-time + **Dual XAI**. |
| **5** | [`05_Production_FastAPI_dan_Automated_Testing.ipynb`](../05_Production_FastAPI_dan_Automated_Testing.ipynb) | Validasi `Pydantic v2`, REST API `FastAPI` (`/health`, `/v1/metrics`, `/v1/predict-fraud`), simulasi request/response JSON nyata via `TestClient`, dan **Automated QA Suite (4/4 PASS)**. |

---

## 3. Hasil Benchmark Terbaru (Test Set: 1.800 Transaksi, 119 Fraud)

| Model | Threshold | ROC-AUC | PR-AUC | F1-Score | Precision | Recall | Net Saved (IDR) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **LightGBM (Modern ML)** | 0.650 | 0.9586 | 0.8890 | 0.8571 | 0.9143 | **0.8067** | **Rp 148.389.544** |
| **XGBoost (Modern ML)** | 0.660 | 0.9532 | 0.8766 | 0.8520 | 0.9135 | 0.7983 | Rp 147.587.756 |
| **FT-Transformer (PyTorch DL)** | 0.830 | **0.9681** | 0.8897 | 0.8505 | 0.9579 | 0.7647 | Rp 140.759.976 |
| **Hybrid Ensemble (ML + DL)** | 0.730 | 0.9659 | **0.8925** | **0.8664** | **0.9592** | 0.7899 | Rp 147.235.305 |

### Hasil Simulasi 3 Skenario Real-Time (Notebook 04)
- **Skenario 1 — Beli Kopi Sore (QRIS)**: `LightGBM=0.4% | XGBoost=0.7% | FT-Transformer=0.5%` → **`HYBRID=0.53% [APPROVE]`**
- **Skenario 2 — Belanja Elektronik Malam (Grey Area)**: `LightGBM=20.2% | XGBoost=32.3% | FT-Transformer=56.8%` → **`HYBRID=45.17% [CHALLENGE_OTP]`**
- **Skenario 3 — Serangan Account Takeover (Dini Hari, Emulator, VPN)**: `LightGBM=96.0% | XGBoost=99.5% | FT-Transformer=99.7%` → **`HYBRID=99.10% [BLOCK_TRANSACTION]`**

---

## 4. Ide Eksperimen Mandiri
1. Di **Notebook 01**, ubah `seed=42` atau tambahkan fitur bisnis baru seperti `is_new_account = (account_age_days < 30).astype(float)`, lalu jalankan ulang Notebook `01 → 04` untuk melihat pengaruhnya ke SHAP & PR-AUC.
2. Di **Notebook 03**, ubah `d_model=48` menjadi `d_model=64` atau `n_layers=2` menjadi `n_layers=3` — perhatikan apakah kurva validasi membaik atau mulai *overfitting*!
3. Di **Notebook 04**, eksperimen dengan mengubah `approve_th` dan `block_th` lalu lihat bagaimana angka *Net Saved (IDR)* ikut berubah.
