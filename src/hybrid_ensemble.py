"""
================================================================================
MODUL 4 (PILAR 3 - HYBRID ENSEMBLE): MENGGABUNGKAN ML + DL & KEPUTUSAN BISNIS
================================================================================
Rahasia Perusahaan Besar (Stripe, PayPal, GoPay, Grab, ShopeePay, Netflix):
--------------------------------------------------------------------------------
Di produksi nyata, perusahaan jarang hanya mengandalkan **1 model tunggal**.
Mereka memakai strategi **Hybrid Ensemble** — menggabungkan beberapa keluarga
model yang punya "cara berpikir berbeda":
- `LightGBM` (Pohon *leaf-wise*)         -> tajam menangkap aturan batas keras.
- `XGBoost` (Pohon *depth-wise*)         -> stabil & tahan noise.
- `PyTorch FT-Transformer` (Attention)   -> jago membaca interaksi halus multi-fitur.

Hasil gabungan bobot (*Weighted Probability Blend*):
    P_hybrid = (w_lgbm × P_lgbm) + (w_xgb × P_xgb) + (w_dl × P_dl)

Keputusan Bisnis 3 Tingkat (Risk Action Tiers):
--------------------------------------------------------------------------------
Model AI hanya mengeluarkan angka peluang (misal `0.62`). Perusahaan kemudian
menerjemahkannya menjadi **aksi produk nyata** agar nasabah asli tidak terganggu:
- Skor < `approve_threshold`  -> **`APPROVE`**           (Transaksi langsung lolos mulus!)
- Di antara ambang batas      -> **`CHALLENGE_OTP`**     (Kirim OTP / verifikasi wajah dulu)
- Skor >= `block_threshold`   -> **`BLOCK_TRANSACTION`** (Blokir otomatis & kirim alert!)
================================================================================
"""

from __future__ import annotations

import os
import time
from typing import Any, Dict, List, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

from src.data_pipeline import TARGET_COL, TabularFeaturePreprocessor
from src.dl_ft_transformer import FTTransformerWrapper
from src.ml_gbdt_pipeline import EnterpriseGBDTModels


def _find_best_f1_threshold(y_true: np.ndarray, probs: np.ndarray) -> float:
    """
    Mencari ambang batas keputusan (threshold) yang memaksimalkan F1-Score
    pada data validasi (`val`), BUKAN pada data ujian (`test`) agar jujur!
    """
    best_th = 0.50
    best_f1 = -1.0
    for th in np.linspace(0.20, 0.85, 66):
        preds = (probs >= th).astype(int)
        score = float(f1_score(y_true, preds, zero_division=0))
        if score > best_f1:
            best_f1 = score
            best_th = float(th)
    return round(best_th, 3)


def _compute_metrics_row(
    model_name: str,
    y_true: np.ndarray,
    probs: np.ndarray,
    amounts_idr: np.ndarray,
    threshold: float,
) -> Dict[str, Any]:
    """
    Menghitung metrik teknis ML/DL sekaligus metrik **dampak bisnis (Rupiah)**.

    Di ruang rapat direksi bank/fintech, angka `PR-AUC` saja sering kurang terasa;
    yang mereka tanya adalah: *"Berapa juta Rupiah uang nasabah yang terselamatkan?"*
    Kita mensimulasikan:
    - True Positive (fraud berhasil diblokir) = menyelamatkan 100% nominal transaksi.
    - False Positive (transaksi asli ikut terblokir) = biaya friksi/CS Rp 25.000 per kasus.
    """
    preds = (probs >= threshold).astype(int)
    tp_mask = (preds == 1) & (y_true == 1)
    fp_mask = (preds == 1) & (y_true == 0)

    fraud_prevented_idr = float(np.sum(amounts_idr[tp_mask]))
    false_alarm_cost_idr = float(np.sum(fp_mask) * 25_000.0)
    net_saved_idr = fraud_prevented_idr - false_alarm_cost_idr

    return {
        "Model": model_name,
        "Threshold": round(threshold, 3),
        "ROC-AUC": round(float(roc_auc_score(y_true, probs)), 4),
        "PR-AUC": round(float(average_precision_score(y_true, probs)), 4),
        "F1-Score": round(float(f1_score(y_true, preds, zero_division=0)), 4),
        "Precision": round(float(precision_score(y_true, preds, zero_division=0)), 4),
        "Recall": round(float(recall_score(y_true, preds, zero_division=0)), 4),
        "Net_Saved_IDR": round(net_saved_idr, 0),
    }


class HybridFraudEngine:
    """
    Mesin Utama (Orchestrator) yang menyatukan seluruh alur kerja End-to-End:
    Preprocessing -> ML (`LightGBM`, `XGBoost`) + DL (`FT-Transformer`)
                  -> Hybrid Blending -> Business Decision + Dual XAI
                  -> Save/Load Artifact untuk Produksi.
    """

    def __init__(
        self,
        weights: Tuple[float, float, float] = (0.35, 0.30, 0.35),
        dl_epochs: int = 18,
        random_state: int = 42,
    ) -> None:
        """
        Args:
            weights: Bobot gabungan `(w_lgbm, w_xgb, w_dl)` yang totalnya = 1.0.
            dl_epochs: Jumlah epoch pelatihan PyTorch FT-Transformer.
            random_state: Seed agar hasil selalu konsisten.
        """
        total_w = sum(weights)
        self.w_lgbm = weights[0] / total_w
        self.w_xgb = weights[1] / total_w
        self.w_dl = weights[2] / total_w
        self.random_state = random_state

        self.preprocessor = TabularFeaturePreprocessor()
        self.gbdt_models = EnterpriseGBDTModels(random_state=random_state)
        self.dl_model = FTTransformerWrapper(
            d_model=48,
            n_heads=4,
            n_layers=2,
            dropout=0.15,
            lr=2e-3,
            batch_size=256,
            epochs=dl_epochs,
            patience=5,
            random_state=random_state,
        )

        # Ambang batas default (akan dikalibrasi otomatis dari data validasi)
        self.thresholds: Dict[str, float] = {
            "lgbm": 0.50,
            "xgb": 0.50,
            "ft_transformer": 0.50,
            "hybrid": 0.50,
        }
        self.approve_threshold: float = 0.30
        self.block_threshold: float = 0.65
        self.benchmark_metrics: List[Dict[str, Any]] = []

    def _blend_probabilities(
        self,
        p_lgbm: np.ndarray,
        p_xgb: np.ndarray,
        p_dl: np.ndarray,
    ) -> np.ndarray:
        """Menghitung skor peluang gabungan (Weighted Average Ensemble)."""
        return self.w_lgbm * p_lgbm + self.w_xgb * p_xgb + self.w_dl * p_dl

    def _tune_ensemble_weights_on_val(
        self,
        p_lgbm_val: np.ndarray,
        p_xgb_val: np.ndarray,
        p_dl_val: np.ndarray,
        y_val: np.ndarray,
    ) -> None:
        """
        Mencari kombinasi bobot `(w_lgbm, w_xgb, w_dl)` terbaik secara cepat
        di data validasi agar Hybrid Ensemble benar-benar optimal.
        """
        best_score = -1.0
        best_w = (self.w_lgbm, self.w_xgb, self.w_dl)

        # Pastikan ketiga model punya kontribusi berarti (>= 0.15) agar tetap hybrid
        for w_lgbm in np.linspace(0.15, 0.55, 9):
            for w_xgb in np.linspace(0.15, 0.55, 9):
                w_dl = 1.0 - w_lgbm - w_xgb
                if w_dl < 0.15 or w_dl > 0.60:
                    continue
                blend = w_lgbm * p_lgbm_val + w_xgb * p_xgb_val + w_dl * p_dl_val
                # Prioritaskan PR-AUC & ROC-AUC gabungan pada data validasi
                score = 0.5 * float(roc_auc_score(y_val, blend)) + 0.5 * float(
                    average_precision_score(y_val, blend)
                )
                if score > best_score:
                    best_score = score
                    best_w = (round(float(w_lgbm), 3), round(float(w_xgb), 3), round(float(w_dl), 3))

        self.w_lgbm, self.w_xgb, self.w_dl = best_w

    def fit(
        self,
        df_train: pd.DataFrame,
        df_val: pd.DataFrame,
        verbose: bool = True,
    ) -> "HybridFraudEngine":
        """
        Melatih seluruh pipa sistem secara berurutan & bebas Data Leakage:
        1. Fit Preprocessor HANYA pada `df_train`.
        2. Transform `df_train` & `df_val` ke format ML dan DL.
        3. Latih LightGBM & XGBoost.
        4. Latih PyTorch FT-Transformer.
        5. Cari bobot & threshold terbaik di `df_val`.
        """
        y_train = df_train[TARGET_COL].to_numpy(dtype=np.int64)
        y_val = df_val[TARGET_COL].to_numpy(dtype=np.int64)

        # --- 1. Preprocessing bebas kebocoran data ---
        self.preprocessor.fit(df_train)
        X_ml_train = self.preprocessor.transform_for_ml(df_train)
        X_ml_val = self.preprocessor.transform_for_ml(df_val)
        X_num_train, X_cat_train = self.preprocessor.transform_for_dl(df_train)
        X_num_val, X_cat_val = self.preprocessor.transform_for_dl(df_val)

        # --- 2. Training Pilar 1: Modern Machine Learning (GBDT) ---
        if verbose:
            print("-> Melatih Pilar 1 (ML): LightGBM & XGBoost...")
        self.gbdt_models.fit(X_ml_train, y_train, X_ml_val, y_val)

        # --- 3. Training Pilar 2: Modern Deep Learning (FT-Transformer) ---
        if verbose:
            print(
                f"-> Melatih Pilar 2 (DL): PyTorch FT-Transformer "
                f"(device={self.dl_model.device})..."
            )
        self.dl_model.fit(
            X_num_train=X_num_train,
            X_cat_train=X_cat_train,
            y_train=y_train,
            X_num_val=X_num_val,
            X_cat_val=X_cat_val,
            y_val=y_val,
            cat_cardinalities=self.preprocessor.cat_cardinalities,
            verbose=verbose,
        )

        # --- 4. Kalibrasi Bobot Hybrid & Ambang Batas Bisnis pada Data Validasi ---
        p_lgbm_val = self.gbdt_models.predict_proba_lgbm(X_ml_val)
        p_xgb_val = self.gbdt_models.predict_proba_xgb(X_ml_val)
        p_dl_val = self.dl_model.predict_proba(X_num_val, X_cat_val)

        self._tune_ensemble_weights_on_val(p_lgbm_val, p_xgb_val, p_dl_val, y_val)
        p_hybrid_val = self._blend_probabilities(p_lgbm_val, p_xgb_val, p_dl_val)

        self.thresholds = {
            "lgbm": _find_best_f1_threshold(y_val, p_lgbm_val),
            "xgb": _find_best_f1_threshold(y_val, p_xgb_val),
            "ft_transformer": _find_best_f1_threshold(y_val, p_dl_val),
            "hybrid": _find_best_f1_threshold(y_val, p_hybrid_val),
        }

        # Buat 3 tingkat aksi bisnis berdasarkan titik F1 optimal hybrid
        opt_th = self.thresholds["hybrid"]
        self.approve_threshold = round(max(0.18, opt_th * 0.55), 3)
        self.block_threshold = round(min(0.85, max(opt_th + 0.12, 0.65)), 3)

        if verbose:
            print(
                f"-> Bobot Hybrid optimal (val): "
                f"LightGBM={self.w_lgbm:.2f}, XGBoost={self.w_xgb:.2f}, "
                f"FT-Transformer={self.w_dl:.2f}"
            )
            print(
                f"-> Aksi Bisnis: < {self.approve_threshold:.2f} APPROVE | "
                f"{self.approve_threshold:.2f}..{self.block_threshold:.2f} CHALLENGE_OTP | "
                f">= {self.block_threshold:.2f} BLOCK_TRANSACTION"
            )
        return self

    def evaluate_all_models(self, df_test: pd.DataFrame) -> pd.DataFrame:
        """
        Menguji keempat pendekatan secara adil (*head-to-head*) pada data ujian (`test`)
        yang belum pernah dilihat selama pelatihan maupun pemilihan threshold.
        """
        y_test = df_test[TARGET_COL].to_numpy(dtype=np.int64)
        amounts_idr = df_test["amount_idr"].to_numpy(dtype=np.float64)

        X_ml_test = self.preprocessor.transform_for_ml(df_test)
        X_num_test, X_cat_test = self.preprocessor.transform_for_dl(df_test)

        p_lgbm = self.gbdt_models.predict_proba_lgbm(X_ml_test)
        p_xgb = self.gbdt_models.predict_proba_xgb(X_ml_test)
        p_dl = self.dl_model.predict_proba(X_num_test, X_cat_test)
        p_hybrid = self._blend_probabilities(p_lgbm, p_xgb, p_dl)

        rows = [
            _compute_metrics_row(
                "LightGBM (Modern ML)", y_test, p_lgbm, amounts_idr, self.thresholds["lgbm"]
            ),
            _compute_metrics_row(
                "XGBoost (Modern ML)", y_test, p_xgb, amounts_idr, self.thresholds["xgb"]
            ),
            _compute_metrics_row(
                "FT-Transformer (PyTorch DL)",
                y_test,
                p_dl,
                amounts_idr,
                self.thresholds["ft_transformer"],
            ),
            _compute_metrics_row(
                "Hybrid Ensemble (ML + DL)",
                y_test,
                p_hybrid,
                amounts_idr,
                self.thresholds["hybrid"],
            ),
        ]
        self.benchmark_metrics = rows
        return pd.DataFrame(rows)

    def _determine_action(self, risk_score: float) -> Tuple[str, str]:
        """Menerjemahkan skor probabilitas risiko menjadi aksi bisnis Fintech."""
        if risk_score < self.approve_threshold:
            return "APPROVE", "Transaksi tampak normal & aman, langsung disetujui."
        if risk_score < self.block_threshold:
            return (
                "CHALLENGE_OTP",
                "Ada pola tidak biasa (Grey Area). Minta verifikasi OTP / biometrik.",
            )
        return (
            "BLOCK_TRANSACTION",
            "Risiko fraud sangat tinggi! Blokir otomatis & kirim peringatan keamanan.",
        )

    def predict_realtime_transaction(
        self,
        raw_tx: Dict[str, Any],
        top_k: int = 4,
    ) -> Dict[str, Any]:
        """
        Inferensi Real-Time untuk 1 transaksi (seperti saat user menekan tombol "Bayar").

        Mengembalikan:
        - Skor masing-masing model (`LightGBM`, `XGBoost`, `FT-Transformer`).
        - Skor akhir `Hybrid Ensemble`.
        - Aksi bisnis (`APPROVE` / `CHALLENGE_OTP` / `BLOCK_TRANSACTION`).
        - Latensi total pemrosesan dalam milidetik (`ms`).
        - **Dual Explainable AI**:
          1. Top faktor risiko versi **TreeSHAP** (dari LightGBM).
          2. Top fitur perhatian versi **Self-Attention** (dari PyTorch FT-Transformer).
        """
        t_start = time.perf_counter()

        df_single = pd.DataFrame([raw_tx])
        X_ml = self.preprocessor.transform_for_ml(df_single)
        X_num, X_cat = self.preprocessor.transform_for_dl(df_single)

        p_lgbm = float(self.gbdt_models.predict_proba_lgbm(X_ml)[0])
        p_xgb = float(self.gbdt_models.predict_proba_xgb(X_ml)[0])
        p_dl = float(self.dl_model.predict_proba(X_num, X_cat)[0])
        p_hybrid = float(
            self.w_lgbm * p_lgbm + self.w_xgb * p_xgb + self.w_dl * p_dl
        )

        action, action_reason = self._determine_action(p_hybrid)

        # Dual Explainable AI (XAI)
        top_shap = self.gbdt_models.explain_single_prediction(X_ml, top_k=top_k)
        top_attention = self.dl_model.explain_attention(
            X_num, X_cat, self.preprocessor.feature_names, top_k=top_k
        )

        latency_ms = (time.perf_counter() - t_start) * 1000.0

        return {
            "fraud_risk_score": round(p_hybrid, 4),
            "risk_percentage": round(p_hybrid * 100.0, 2),
            "decision": action,
            "decision_reason": action_reason,
            "model_breakdown": {
                "lightgbm_score": round(p_lgbm, 4),
                "xgboost_score": round(p_xgb, 4),
                "ft_transformer_dl_score": round(p_dl, 4),
                "weights": {
                    "lightgbm": self.w_lgbm,
                    "xgboost": self.w_xgb,
                    "ft_transformer": self.w_dl,
                },
            },
            "thresholds": {
                "approve_below": self.approve_threshold,
                "block_at_or_above": self.block_threshold,
            },
            "explainability": {
                "ml_treeshap_top_drivers": top_shap,
                "dl_transformer_top_attention": top_attention,
            },
            "latency_ms": round(latency_ms, 2),
        }

    def save(self, artifact_dir: str) -> None:
        """
        Menyimpan seluruh artefak sistem ke folder `artifacts/` dengan format terbaik:
        - `ft_transformer.pt`      -> Bobot & config PyTorch resmi.
        - `hybrid_pipeline.joblib` -> Preprocessor, LightGBM, XGBoost, threshold, & metrik.
        """
        os.makedirs(artifact_dir, exist_ok=True)
        pt_path = os.path.join(artifact_dir, "ft_transformer.pt")
        joblib_path = os.path.join(artifact_dir, "hybrid_pipeline.joblib")

        self.dl_model.save_checkpoint(pt_path)
        payload = {
            "preprocessor": self.preprocessor,
            "gbdt_models": self.gbdt_models,
            "weights": (self.w_lgbm, self.w_xgb, self.w_dl),
            "thresholds": self.thresholds,
            "approve_threshold": self.approve_threshold,
            "block_threshold": self.block_threshold,
            "benchmark_metrics": self.benchmark_metrics,
            "random_state": self.random_state,
        }
        joblib.dump(payload, joblib_path)

    @classmethod
    def load(cls, artifact_dir: str) -> "HybridFraudEngine":
        """Memuat ulang seluruh mesin AI (ML + DL) dari disk dalam hitungan detik."""
        pt_path = os.path.join(artifact_dir, "ft_transformer.pt")
        joblib_path = os.path.join(artifact_dir, "hybrid_pipeline.joblib")

        if not os.path.exists(pt_path) or not os.path.exists(joblib_path):
            raise FileNotFoundError(
                f"Artefak model belum ditemukan di '{artifact_dir}'. "
                f"Jalankan `python run_demo.py` terlebih dahulu untuk melatih & menyimpan model."
            )

        payload = joblib.load(joblib_path)
        engine = cls(
            weights=payload["weights"],
            random_state=payload.get("random_state", 42),
        )
        engine.preprocessor = payload["preprocessor"]
        engine.gbdt_models = payload["gbdt_models"]
        engine.thresholds = payload["thresholds"]
        engine.approve_threshold = payload["approve_threshold"]
        engine.block_threshold = payload["block_threshold"]
        engine.benchmark_metrics = payload.get("benchmark_metrics", [])
        engine.dl_model = FTTransformerWrapper.load_checkpoint(pt_path)
        return engine
