"""
================================================================================
MODUL 5 (PILAR 4 - PRODUCTION SERVING): FASTAPI MICROSERVICE REAL-TIME
================================================================================
Bagaimana model AI yang sudah pintar bisa dipakai oleh jutaan pengguna aplikasi
GoPay, Shopee, atau Mobile Banking?
--------------------------------------------------------------------------------
Aplikasi HP (Android/iOS) **tidak** menyimpan model Python di dalam HP.
Sebagai gantinya, model ML + DL dibungkus menjadi **Microservice REST API**
menggunakan **FastAPI** — framework Python paling populer saat ini di perusahaan
teknologi karena:
1. Super cepat & modern (mendukung `async` dan dokumentasi otomatis `/docs`).
2. Memakai **Pydantic** untuk memvalidasi setiap input transaksi secara ketat
   (misal menolak nominal negatif atau jam 25:00 sebelum sempat masuk ke AI!).
3. Model dimuat **sekali saja saat server menyala** (bukan tiap kali ada request)
   sehingga latensi prediksi tetap hitungan milidetik.

Cara menjalankan server API ini secara lokal:
    .venv/bin/uvicorn src.production_api:app --host 0.0.0.0 --port 8000 --reload
Lalu buka dokumentasi interaktif Swagger UI di:
    http://localhost:8000/docs
================================================================================
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from typing import Any, Dict, List

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, ConfigDict, Field

from src.hybrid_ensemble import HybridFraudEngine

# Lokasi penyimpanan artefak model (bisa diubah lewat Environment Variable di Docker/Cloud)
ARTIFACT_DIR = os.environ.get(
    "FRAUD_ARTIFACT_DIR",
    os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "artifacts"),
)


# ------------------------------------------------------------------------------
# 1. SKEMA VALIDASI INPUT & OUTPUT (PYDANTIC V2)
# ------------------------------------------------------------------------------
class TransactionRequest(BaseModel):
    """
    Kontrak data (API Schema) untuk transaksi yang masuk ke mesin AI.
    Setiap kolom diberi batasan logis (`ge`, `le`, `gt`) agar data sampah
    langsung ditolak di pintu depan (HTTP 422 Unprocessable Entity).
    """

    model_config = ConfigDict(
        json_schema_extra={
            "example": {
                "amount_idr": 18500000,
                "avg_user_amount_idr": 250000,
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
        }
    )

    amount_idr: float = Field(..., gt=0, description="Nominal transaksi saat ini dalam Rupiah")
    avg_user_amount_idr: float = Field(
        ..., gt=0, description="Rata-rata nominal transaksi historis pengguna (Rupiah)"
    )
    tx_count_1h: int = Field(
        ..., ge=0, le=500, description="Jumlah transaksi pengguna dalam 1 jam terakhir"
    )
    distance_from_home_km: float = Field(
        ..., ge=0, description="Jarak lokasi transaksi dari lokasi rumah biasanya (km)"
    )
    device_trust_score: float = Field(
        ..., ge=0.0, le=1.0, description="Skor kepercayaan perangkat (0=baru/asing, 1=terpercaya)"
    )
    account_age_days: float = Field(
        ..., ge=0, description="Umur akun sejak pendaftaran dalam hari"
    )
    hour_of_day: int = Field(
        ..., ge=0, le=23, description="Jam terjadinya transaksi (0 sampai 23 WIB)"
    )
    ip_risk_score: float = Field(
        ..., ge=0.0, le=1.0, description="Skor risiko alamat IP (0=aman, 1=VPN/Proxy/Botnet)"
    )
    payment_method: str = Field(
        ..., description="Contoh: QRIS, VIRTUAL_ACCOUNT, CREDIT_CARD, E_WALLET, PAYLATER"
    )
    merchant_category: str = Field(
        ...,
        description="Contoh: FOOD_BEVERAGE, ELECTRONICS, DIGITAL_VOUCHER, CRYPTO_FX, FASHION, TRAVEL",
    )
    device_os: str = Field(
        ..., description="Contoh: ANDROID, IOS, WEB_DESKTOP, EMULATOR"
    )


class FraudPredictionResponse(BaseModel):
    """Format jawaban JSON terstruktur yang dikirim kembali ke aplikasi pemanggil."""

    fraud_risk_score: float
    risk_percentage: float
    decision: str
    decision_reason: str
    model_breakdown: Dict[str, Any]
    thresholds: Dict[str, float]
    explainability: Dict[str, List[Dict[str, Any]]]
    latency_ms: float


# ------------------------------------------------------------------------------
# 2. INISIALISASI ENGINE SAAT SERVER STARTUP (LIFESPAN)
# ------------------------------------------------------------------------------
_engine_holder: Dict[str, HybridFraudEngine | None] = {"engine": None}


def get_engine() -> HybridFraudEngine:
    """
    Mengambil instance model yang sudah ada di memori (Singleton Pattern).
    Jika belum dimuat (misal saat testing tanpa lifespan), otomatis memuat dari disk.
    """
    if _engine_holder["engine"] is None:
        if not os.path.exists(os.path.join(ARTIFACT_DIR, "hybrid_pipeline.joblib")):
            raise HTTPException(
                status_code=503,
                detail=(
                    f"Model belum tersedia di '{ARTIFACT_DIR}'. "
                    "Jalankan `python run_demo.py` untuk melatih & menyimpan model terlebih dahulu."
                ),
            )
        _engine_holder["engine"] = HybridFraudEngine.load(ARTIFACT_DIR)
    return _engine_holder["engine"]


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Memuat model ke RAM sekali saja saat server FastAPI mulai menyala."""
    if os.path.exists(os.path.join(ARTIFACT_DIR, "hybrid_pipeline.joblib")):
        _engine_holder["engine"] = HybridFraudEngine.load(ARTIFACT_DIR)
    yield
    _engine_holder["engine"] = None


app = FastAPI(
    title="Enterprise Real-Time Fraud Detection API (ML + DL Hybrid)",
    description=(
        "Microservice produksi berbasis **LightGBM + XGBoost (Modern ML)** dan "
        "**PyTorch FT-Transformer (Modern DL)** lengkap dengan **Dual Explainable AI** "
        "(TreeSHAP & Self-Attention Map)."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ------------------------------------------------------------------------------
# 3. ENDPOINTS API PRODUKSI
# ------------------------------------------------------------------------------
@app.get("/health", tags=["Monitoring"])
def health_check() -> Dict[str, Any]:
    """
    Endpoint standar Kubernetes / Cloud Load Balancer untuk mengecek apakah
    server hidup dan model AI siap melayani trafik pengguna.
    """
    artifacts_ready = os.path.exists(
        os.path.join(ARTIFACT_DIR, "hybrid_pipeline.joblib")
    ) and os.path.exists(os.path.join(ARTIFACT_DIR, "ft_transformer.pt"))

    return {
        "status": "ok",
        "service": "enterprise-ai-fraud-detection",
        "artifacts_ready": artifacts_ready,
        "engine_loaded_in_memory": _engine_holder["engine"] is not None,
        "models": ["LightGBM", "XGBoost", "PyTorch FT-Transformer", "Hybrid Ensemble"],
    }


@app.get("/v1/metrics", tags=["Evaluation"])
def get_model_metrics() -> Dict[str, Any]:
    """
    Menampilkan hasil perbandingan performa (ROC-AUC, PR-AUC, F1, Precision,
    Recall, & estimasi Rupiah terselamatkan) pada data ujian (`test set`).
    """
    engine = get_engine()
    return {
        "weights": {
            "lightgbm": engine.w_lgbm,
            "xgboost": engine.w_xgb,
            "ft_transformer": engine.w_dl,
        },
        "thresholds": {
            "approve_below": engine.approve_threshold,
            "block_at_or_above": engine.block_threshold,
        },
        "benchmark_metrics": engine.benchmark_metrics,
    }


@app.post(
    "/v1/predict-fraud",
    response_model=FraudPredictionResponse,
    tags=["Inference"],
)
def predict_fraud(tx: TransactionRequest) -> FraudPredictionResponse:
    """
    Menilai risiko penipuan (fraud) untuk 1 transaksi secara real-time lengkap
    dengan penjelasan **TreeSHAP** (ML) dan **Self-Attention** (Deep Learning).
    """
    engine = get_engine()
    result = engine.predict_realtime_transaction(tx.model_dump())
    return FraudPredictionResponse(**result)
