"""
================================================================================
DEMO END-TO-END: ENTERPRISE REAL-TIME FRAUD DETECTION (ML + DL HYBRID)
================================================================================
File ini adalah "pintu masuk utama" untuk belajar & menjalankan seluruh sistem
dari awal sampai akhir hanya dengan 1 perintah:

    .venv/bin/python run_demo.py

Apa saja yang akan kamu lihat di terminal?
1. Pembuatan 12.000 data transaksi Fintech Indonesia realistis + pembagian
   Stratified `train` (70%), `val` (15%), `test` (15%).
2. Pelatihan **Pilar 1 (Modern ML)**: `LightGBM` & `XGBoost`.
3. Pelatihan **Pilar 2 (Modern DL)**: `PyTorch FT-Transformer` (Self-Attention).
4. Tabel perbandingan **Head-to-Head** (ROC-AUC, PR-AUC, F1, Precision, Recall,
   & estimasi Rupiah terselamatkan!) serta penyimpanan artefak ke `artifacts/`.
5. Simulasi **3 Transaksi Real-Time** (Normal, Grey Area, & Serangan Fraud)
   lengkap dengan penjelasan **Dual Explainable AI** (TreeSHAP + Attention Map)!
================================================================================
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict

from src.data_pipeline import (
    TARGET_COL,
    create_stratified_splits,
    generate_fintech_transactions,
)
from src.hybrid_ensemble import HybridFraudEngine

ARTIFACT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "artifacts")


def _format_rupiah(value: float) -> str:
    """Memformat angka float menjadi format mata uang Rupiah rapi (misal Rp 12.500.000)."""
    sign = "-" if value < 0 else ""
    abs_val = abs(int(round(value)))
    formatted = f"{abs_val:,}".replace(",", ".")
    return f"{sign}Rp {formatted}"


def _print_banner(title: str) -> None:
    line = "=" * 78
    print(f"\n{line}\n{title}\n{line}")


def _print_simulation_result(label: str, tx: Dict[str, Any], result: Dict[str, Any]) -> None:
    """Menampilkan hasil prediksi + alasan AI dengan bahasa sederhana."""
    print(f"\n--- {label} ---")
    print(
        f"Profil Transaksi : {_format_rupiah(tx['amount_idr'])} "
        f"(rata-rata user {_format_rupiah(tx['avg_user_amount_idr'])}) | "
        f"Jam {tx['hour_of_day']:02d}:00 WIB | {tx['payment_method']} @ {tx['merchant_category']}"
    )
    print(
        f"Sinyal Risiko    : {tx['device_os']} | trust={tx['device_trust_score']:.2f} | "
        f"ip_risk={tx['ip_risk_score']:.2f} | tx_1h={tx['tx_count_1h']}x | "
        f"jarak={tx['distance_from_home_km']} km | umur_akun={tx['account_age_days']} hari"
    )
    mb = result["model_breakdown"]
    print(
        f"Skor Per Model   : LightGBM={mb['lightgbm_score']*100:.1f}% | "
        f"XGBoost={mb['xgboost_score']*100:.1f}% | "
        f"FT-Transformer(DL)={mb['ft_transformer_dl_score']*100:.1f}%"
    )
    print(
        f"Skor HYBRID      : {result['risk_percentage']:.2f}%  ==>  "
        f"KEPUTUSAN: [{result['decision']}] (Latensi: {result['latency_ms']:.2f} ms)"
    )
    print(f"Keterangan       : {result['decision_reason']}")

    print("  [XAI 1 - LightGBM TreeSHAP (Faktor Penentu Utama)]:")
    for item in result["explainability"]["ml_treeshap_top_drivers"]:
        arrow = "▲" if item["direction"] == "MENAIKKAN_RISIKO" else "▼"
        print(
            f"    {arrow} {item['feature']:<24} = {item['value']:<12} | "
            f"SHAP={item['shap_contribution']:+.4f} ({item['direction']})"
        )

    print("  [XAI 2 - PyTorch FT-Transformer (Fokus Perhatian Self-Attention)]:")
    for item in result["explainability"]["dl_transformer_top_attention"]:
        bar = "█" * max(1, int(round(item["attention_pct"] / 2.5)))
        print(
            f"    • {item['feature']:<24} : {item['attention_pct']:5.2f}%  {bar}"
        )


def main() -> None:
    t0 = time.perf_counter()

    _print_banner(
        "ENTERPRISE REAL-TIME FRAUD DETECTION SYSTEM\n"
        "Modern ML (LightGBM + XGBoost) + Modern DL (PyTorch FT-Transformer) + FastAPI"
    )

    # ------------------------------------------------------------------
    # LANGKAH 1: DATA GENERATION & STRATIFIED SPLIT (BEBAS DATA LEAKAGE)
    # ------------------------------------------------------------------
    print("\n[LANGKAH 1/5] Membuat simulasi 12.000 transaksi Fintech Indonesia...")
    df = generate_fintech_transactions(n_samples=12000, seed=42)
    df_train, df_val, df_test = create_stratified_splits(df, seed=42)

    print(f"   Total Data  : {len(df):,} transaksi | Rasio Fraud: {df[TARGET_COL].mean()*100:.2f}%")
    print(
        f"   Train (70%) : {len(df_train):,} baris (fraud={df_train[TARGET_COL].sum()})"
    )
    print(
        f"   Val   (15%) : {len(df_val):,} baris (fraud={df_val[TARGET_COL].sum()})"
    )
    print(
        f"   Test  (15%) : {len(df_test):,} baris (fraud={df_test[TARGET_COL].sum()}) "
        "-> brankas ujian akhir!"
    )

    # ------------------------------------------------------------------
    # LANGKAH 2 & 3: TRAINING HYBRID ENGINE (ML + DL)
    # ------------------------------------------------------------------
    print("\n[LANGKAH 2/5 & 3/5] Melatih Machine Learning (GBDT) & Deep Learning (FT-Transformer)...")
    engine = HybridFraudEngine(dl_epochs=18, random_state=42)
    engine.fit(df_train, df_val, verbose=True)

    # ------------------------------------------------------------------
    # LANGKAH 4: EVALUASI HEAD-TO-HEAD & SIMPAN ARTEFAK MODEL
    # ------------------------------------------------------------------
    print("\n[LANGKAH 4/5] Evaluasi Head-to-Head pada Data Ujian (Test Set)...")
    metrics_df = engine.evaluate_all_models(df_test)

    print("\n" + "-" * 96)
    print(
        f"{'Model':<28} {'Thresh':>6} {'ROC-AUC':>8} {'PR-AUC':>8} "
        f"{'F1':>7} {'Prec':>7} {'Recall':>7} {'Net Saved (IDR)':>18}"
    )
    print("-" * 96)
    for _, row in metrics_df.iterrows():
        print(
            f"{row['Model']:<28} {row['Threshold']:>6.3f} {row['ROC-AUC']:>8.4f} "
            f"{row['PR-AUC']:>8.4f} {row['F1-Score']:>7.4f} {row['Precision']:>7.4f} "
            f"{row['Recall']:>7.4f} {_format_rupiah(row['Net_Saved_IDR']):>18}"
        )
    print("-" * 96)

    engine.save(ARTIFACT_DIR)
    print(f"\n-> Artefak model berhasil disimpan ke: {ARTIFACT_DIR}")
    print("   • ft_transformer.pt      (Bobot PyTorch Deep Learning)")
    print("   • hybrid_pipeline.joblib (Preprocessor + LightGBM + XGBoost + Threshold)")

    # ------------------------------------------------------------------
    # LANGKAH 5: SIMULASI 3 TRANSAKSI REAL-TIME + DUAL XAI
    # ------------------------------------------------------------------
    _print_banner("[LANGKAH 5/5] SIMULASI REAL-TIME 3 TRANSAKSI & EXPLAINABLE AI (XAI)")

    scenarios = [
        (
            "Skenario 1: Transaksi Normal (Beli Kopi Sore via QRIS)",
            {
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
            },
        ),
        (
            "Skenario 2: Transaksi Mencurigakan / Grey Area (Belanja Elektronik Malam)",
            {
                "amount_idr": 2_400_000,
                "avg_user_amount_idr": 400_000,
                "tx_count_1h": 2,
                "distance_from_home_km": 48.0,
                "device_trust_score": 0.42,
                "account_age_days": 110,
                "hour_of_day": 23,
                "ip_risk_score": 0.48,
                "payment_method": "PAYLATER",
                "merchant_category": "ELECTRONICS",
                "device_os": "WEB_DESKTOP",
            },
        ),
        (
            "Skenario 3: Serangan Fraud Account Takeover (Dini Hari, Emulator, VPN)",
            {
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
            },
        ),
    ]

    for label, tx in scenarios:
        result = engine.predict_realtime_transaction(tx, top_k=4)
        _print_simulation_result(label, tx, result)

    total_sec = time.perf_counter() - t0
    _print_banner(
        f"SELESAI dalam {total_sec:.1f} detik!\n"
        "Coba jalankan API Produksi dengan:\n"
        "  .venv/bin/uvicorn src.production_api:app --host 0.0.0.0 --port 8000\n"
        "Lalu buka Swagger UI di browser: http://localhost:8000/docs"
    )


if __name__ == "__main__":
    main()
