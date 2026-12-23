"""
================================================================================
ENTERPRISE REAL-TIME FRAUD DETECTION SYSTEM (ML + DL HYBRID)
================================================================================
Paket `src` ini memisahkan seluruh sistem AI menjadi modul-modul rapi
(Modular Architecture) persis seperti standar engineering di perusahaan besar:

1. `data_pipeline.py`     -> Simulasi data transaksi Fintech & Feature Engineering
                             yang bebas Data Leakage.
2. `ml_gbdt_pipeline.py`  -> Pilar 1 (Modern Machine Learning): LightGBM + XGBoost
                             lengkap dengan Explainable AI (TreeSHAP).
3. `dl_ft_transformer.py` -> Pilar 2 (Modern Deep Learning): PyTorch FT-Transformer
                             (Self-Attention untuk data tabel) + Attention Map.
4. `hybrid_ensemble.py`   -> Pilar 3 (Hybrid Ensemble): Menggabungkan ML + DL,
                             evaluasi bisnis (Rupiah terselamatkan), dan save/load.
5. `production_api.py`    -> Pilar 4 (Production Serving): Microservice FastAPI
                             agar model bisa dipanggil oleh aplikasi HP/Web.
================================================================================
"""

__all__ = [
    "data_pipeline",
    "ml_gbdt_pipeline",
    "dl_ft_transformer",
    "hybrid_ensemble",
    "production_api",
]
