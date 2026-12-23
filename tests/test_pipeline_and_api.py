"""
================================================================================
PENGUJIAN OTOMATIS (UNIT & INTEGRATION TESTS) - STANDAR ENGINEERING INDUSTRI
================================================================================
Mengapa perusahaan wajib menulis `pytest` untuk proyek ML/DL?
Agar ketika ada perubahan kode di masa depan, kita yakin 100%:
1. Preprocessor aman terhadap kategori baru (`<UNK>`) tanpa crash di produksi.
2. Arsitektur PyTorch `FT-Transformer` mengeluarkan shape tensor yang benar dan
   bobot perhatian (`[CLS]` Attention) berjumlah tepat `1.0` (100%).
3. Model hasil training + save + load tetap akurat (`ROC-AUC > 0.90`).
4. Endpoint FastAPI (`/health`, `/v1/metrics`, `/v1/predict-fraud`) berfungsi
   normal, memvalidasi input, dan memberi skor jauh lebih tinggi untuk fraud.
================================================================================
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import pytest
import torch
from fastapi.testclient import TestClient

# Pastikan root project masuk sys.path saat pytest dijalankan dari mana saja
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from src.data_pipeline import (
    TabularFeaturePreprocessor,
    create_stratified_splits,
    generate_fintech_transactions,
)
from src.dl_ft_transformer import FTTransformerClassifier
from src.hybrid_ensemble import HybridFraudEngine
from src.production_api import app


NORMAL_TX = {
    "amount_idr": 45_000,
    "avg_user_amount_idr": 85_000,
    "tx_count_1h": 1,
    "distance_from_home_km": 2.4,
    "device_trust_score": 0.94,
    "account_age_days": 640,
    "hour_of_day": 15,
    "ip_risk_score": 0.08,
    "payment_method": "QRIS",
    "merchant_category": "FOOD_BEVERAGE",
    "device_os": "ANDROID",
}

FRAUD_TX = {
    "amount_idr": 18_500_000,
    "avg_user_amount_idr": 250_000,
    "tx_count_1h": 7,
    "distance_from_home_km": 480.0,
    "device_trust_score": 0.08,
    "account_age_days": 5,
    "hour_of_day": 2,
    "ip_risk_score": 0.92,
    "payment_method": "CREDIT_CARD",
    "merchant_category": "DIGITAL_VOUCHER",
    "device_os": "EMULATOR",
}


def test_preprocessor_handles_unseen_unknown_categories() -> None:
    """Memastikan kategori baru di produksi otomatis dipetakan ke indeks 0 (<UNK>)."""
    df = generate_fintech_transactions(n_samples=400, seed=7)
    df_train, _, _ = create_stratified_splits(df, seed=7)

    prep = TabularFeaturePreprocessor().fit(df_train)

    # Transaksi dengan nilai kategori baru yang TIDAK ADA di data training
    unseen_row = pd.DataFrame([{
        **NORMAL_TX,
        "payment_method": "BI_FAST_FUTURE",
        "merchant_category": "METAVERSE_GOODS",
        "device_os": "HARMONY_OS",
    }])

    X_ml = prep.transform_for_ml(unseen_row)
    X_num, X_cat = prep.transform_for_dl(unseen_row)

    assert X_ml.shape == (1, len(prep.feature_names))
    assert X_num.shape == (1, len(prep.numeric_cols))
    assert X_num.dtype == np.float32
    assert X_cat.dtype == np.int64
    # Semua kolom kategori baru harus jatuh ke indeks 0 (<UNK>)
    assert np.all(X_cat == 0)
    assert np.all(np.isfinite(X_num))


def test_ft_transformer_shapes_and_attention_normalization() -> None:
    """Memastikan output shape logits [B, 1] dan attention map berjumlah 1.0."""
    n_num = 14
    cat_cards = [6, 7, 5]
    batch_size = 8

    model = FTTransformerClassifier(
        n_num_features=n_num,
        cat_cardinalities=cat_cards,
        d_model=32,
        n_heads=4,
        n_layers=2,
        dropout=0.1,
    )
    model.eval()

    x_num = torch.randn(batch_size, n_num)
    x_cat = torch.stack([torch.randint(0, c, (batch_size,)) for c in cat_cards], dim=1)

    with torch.no_grad():
        logits, attn_weights = model(x_num, x_cat, return_attention=True)

    expected_tokens = 1 + n_num + len(cat_cards)
    assert logits.shape == (batch_size, 1)
    assert attn_weights.shape == (batch_size, expected_tokens, expected_tokens)

    # Baris perhatian [CLS] ke semua token (termasuk dirinya sendiri) harus berjumlah 1.0
    row_sums = attn_weights[:, 0, :].sum(dim=-1)
    assert torch.allclose(row_sums, torch.ones(batch_size), atol=1e-5)


def test_hybrid_train_save_reload_and_accuracy(tmp_path) -> None:
    """
    Pengujian integrasi penuh: generate data -> train ML + DL -> save -> reload
    -> pastikan ROC-AUC > 0.90 dan prediksi sebelum/sesudah reload identik!
    """
    df = generate_fintech_transactions(n_samples=6000, seed=123)
    df_train, df_val, df_test = create_stratified_splits(df, seed=123)

    engine = HybridFraudEngine(dl_epochs=10, random_state=123)
    engine.fit(df_train, df_val, verbose=False)

    metrics_df = engine.evaluate_all_models(df_test)
    for _, row in metrics_df.iterrows():
        assert row["ROC-AUC"] > 0.90, f"{row['Model']} ROC-AUC terlalu rendah: {row['ROC-AUC']}"

    before_pred = engine.predict_realtime_transaction(FRAUD_TX)

    save_dir = str(tmp_path / "artifacts")
    engine.save(save_dir)
    reloaded = HybridFraudEngine.load(save_dir)
    after_pred = reloaded.predict_realtime_transaction(FRAUD_TX)

    assert before_pred["fraud_risk_score"] == pytest.approx(
        after_pred["fraud_risk_score"], abs=1e-4
    )
    assert after_pred["decision"] == before_pred["decision"]
    assert len(after_pred["explainability"]["ml_treeshap_top_drivers"]) == 4
    assert len(after_pred["explainability"]["dl_transformer_top_attention"]) == 4


def test_fastapi_endpoints_with_saved_artifacts() -> None:
    """
    Menguji microservice FastAPI menggunakan artefak yang sudah dibuat `run_demo.py`.
    Memverifikasi /health, /v1/metrics, /v1/predict-fraud, dan validasi input HTTP 422.
    """
    artifact_dir = os.path.join(PROJECT_ROOT, "artifacts")
    assert os.path.exists(os.path.join(artifact_dir, "ft_transformer.pt")), (
        "Jalankan `run_demo.py` sebelum menjalankan test API."
    )

    with TestClient(app) as client:
        # 1. Health check
        resp_health = client.get("/health")
        assert resp_health.status_code == 200
        health = resp_health.json()
        assert health["status"] == "ok"
        assert health["artifacts_ready"] is True
        assert health["engine_loaded_in_memory"] is True

        # 2. Benchmark metrics endpoint
        resp_metrics = client.get("/v1/metrics")
        assert resp_metrics.status_code == 200
        metrics_data = resp_metrics.json()
        assert len(metrics_data["benchmark_metrics"]) == 4
        for row in metrics_data["benchmark_metrics"]:
            assert row["ROC-AUC"] > 0.90

        # 3. Predict normal vs fraud
        resp_normal = client.post("/v1/predict-fraud", json=NORMAL_TX)
        resp_fraud = client.post("/v1/predict-fraud", json=FRAUD_TX)
        assert resp_normal.status_code == 200
        assert resp_fraud.status_code == 200

        normal_out = resp_normal.json()
        fraud_out = resp_fraud.json()

        assert fraud_out["fraud_risk_score"] > normal_out["fraud_risk_score"]
        assert normal_out["decision"] == "APPROVE"
        assert fraud_out["decision"] == "BLOCK_TRANSACTION"

        # 4. Validasi input Pydantic (jam 25 harus ditolak HTTP 422)
        bad_tx = {**NORMAL_TX, "hour_of_day": 25}
        resp_bad = client.post("/v1/predict-fraud", json=bad_tx)
        assert resp_bad.status_code == 422
