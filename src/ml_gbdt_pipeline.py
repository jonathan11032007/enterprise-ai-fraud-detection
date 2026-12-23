"""
================================================================================
MODUL 2 (PILAR 1 - MODERN MACHINE LEARNING): LIGHTGBM & XGBOOST + TREESHAP
================================================================================
Mengapa perusahaan raksasa (Stripe, GoTo/GoPay, Grab, Uber, Shopee, Bank Global)
masih menjadikan GBDT (Gradient Boosted Decision Trees) sebagai raja #1 untuk
data tabel?
--------------------------------------------------------------------------------
1. Sangat jago membaca aturan ambang batas tajam (misal: `tx_count_1h >= 5`).
2. Latensi prediksi hitungan sub-milidetik (~1-2 ms) di CPU biasa!
3. Tahan terhadap fitur dengan skala berbeda dan mudah diaudit oleh regulator
   keuangan (seperti OJK / Bank Indonesia) menggunakan **TreeSHAP**.

Analogi Sederhana Cara Kerja GBDT (Boosting):
--------------------------------------------------------------------------------
Bayangkan kamu memiliki 100 detektif junior.
- Detektif #1 membuat tebakan awal -> lalu kita lihat transaksi mana yang salah tebak.
- Detektif #2 KHUSUS belajar memperbaiki kesalahan Detektif #1.
- Detektif #3 belajar memperbaiki sisa kesalahan gabungan Detektif #1 + #2.
... terus begitu sampai error mengecil, lalu berhenti otomatis (`early_stopping`)
sebelum mereka "menghafal mati" data latih (overfitting)!

Perbedaan singkat LightGBM vs XGBoost:
- **LightGBM (Microsoft)**: menumbuhkan pohon secara **leaf-wise** (memecah daun
  yang paling banyak mengurangi error). Super cepat & hemat memori.
- **XGBoost (Chen & Guestrin)**: menumbuhkan pohon secara **depth-wise** (menjaga
  pohon tetap seimbang per level). Sangat stabil dan akurat di berbagai kasus.
================================================================================
"""

from __future__ import annotations

from typing import Any, Dict, List

import lightgbm as lgb
import numpy as np
import pandas as pd
import xgboost as xgb


class EnterpriseGBDTModels:
    """
    Pembungkus (Wrapper) standar industri untuk melatih, memprediksi, dan
    menjelaskan dua model Machine Learning terbaik: **LightGBM** dan **XGBoost**.
    """

    def __init__(self, random_state: int = 42) -> None:
        self.random_state = random_state
        self.lgbm_model: lgb.LGBMClassifier | None = None
        self.xgb_model: xgb.XGBClassifier | None = None
        self.feature_names: List[str] = []

    def fit(
        self,
        X_train: pd.DataFrame,
        y_train: np.ndarray,
        X_val: pd.DataFrame,
        y_val: np.ndarray,
    ) -> "EnterpriseGBDTModels":
        """
        Melatih LightGBM dan XGBoost dengan pengawasan data validasi (Early Stopping).

        Kamus Hyperparameter Penting:
        - `n_estimators=400`: Jumlah maksimal pohon (detektif) yang boleh dibuat.
        - `learning_rate=0.04`: "Langkah belajar". Kecil = belajar pelan tapi teliti.
        - `num_leaves=31` / `max_depth=5`: Membatasi kerumitan tiap pohon agar tidak
          menghafal data latih (mencegah Overfitting).
        - `subsample=0.85` & `colsample_bytree=0.85`: Setiap pohon hanya melihat 85%
          baris & 85% kolom acak agar pohon beragam dan tidak saling meniru.
        - `scale_pos_weight`: Karena fraud itu langka (~5%), kita memberi "bobot nilai"
          lebih besar saat model salah menebak transaksi fraud (Class Imbalance Fix!).
        """
        self.feature_names = list(X_train.columns)

        # Hitung rasio kelas normal dibanding fraud untuk menyeimbangkan fokus model
        pos_count = max(int(np.sum(y_train == 1)), 1)
        neg_count = int(np.sum(y_train == 0))
        scale_pos_weight = neg_count / pos_count

        # ------------------------------------------------------------------
        # 1. TRAINING LIGHTGBM (Buatan Microsoft)
        # ------------------------------------------------------------------
        self.lgbm_model = lgb.LGBMClassifier(
            n_estimators=400,
            learning_rate=0.04,
            num_leaves=31,
            subsample_for_bin=50000,
            colsample_bytree=0.85,
            subsample=0.85,
            subsample_freq=1,
            scale_pos_weight=scale_pos_weight,
            random_state=self.random_state,
            n_jobs=-1,
            verbose=-1,
        )
        self.lgbm_model.fit(
            X_train,
            y_train,
            eval_X=X_val,
            eval_y=y_val,
            eval_metric="average_precision",  # PR-AUC sangat cocok untuk data timpang!
            callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)],
        )

        # ------------------------------------------------------------------
        # 2. TRAINING XGBOOST (Standar Emas Kompetisi & Perbankan Global)
        # ------------------------------------------------------------------
        self.xgb_model = xgb.XGBClassifier(
            n_estimators=400,
            learning_rate=0.04,
            max_depth=5,
            colsample_bytree=0.85,
            subsample=0.85,
            scale_pos_weight=scale_pos_weight,
            eval_metric="aucpr",  # Area Under Precision-Recall Curve
            early_stopping_rounds=30,
            random_state=self.random_state,
            n_jobs=-1,
            tree_method="hist",  # Histogram split: jauh lebih cepat di dataset besar
        )
        self.xgb_model.fit(
            X_train,
            y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )

        return self

    def predict_proba_lgbm(self, X_ml: pd.DataFrame) -> np.ndarray:
        """Mengembalikan probabilitas fraud (0.0 .. 1.0) dari model LightGBM."""
        if self.lgbm_model is None:
            raise RuntimeError("Model LightGBM belum dilatih! Panggil .fit() dulu.")
        # Kolom index [:, 1] adalah peluang kelas 1 (is_fraud == 1)
        return self.lgbm_model.predict_proba(X_ml)[:, 1]

    def predict_proba_xgb(self, X_ml: pd.DataFrame) -> np.ndarray:
        """Mengembalikan probabilitas fraud (0.0 .. 1.0) dari model XGBoost."""
        if self.xgb_model is None:
            raise RuntimeError("Model XGBoost belum dilatih! Panggil .fit() dulu.")
        return self.xgb_model.predict_proba(X_ml)[:, 1]

    def explain_single_prediction(
        self,
        X_single_row_df: pd.DataFrame,
        top_k: int = 4,
    ) -> List[Dict[str, Any]]:
        """
        Explainable AI (XAI) bawaan industri menggunakan **Exact TreeSHAP**.

        Mengapa ini wajib di bank / Fintech?
        Bayangkan kartu kredit nasabah diblokir, lalu nasabah bertanya "Kenapa?!".
        Perusahaan tidak boleh menjawab "Karena kata AI begitu".
        Dengan `pred_contrib=True` milik LightGBM, skor log-odds prediksi dipecah
        secara matematis tepat menjadi:

            Skor_Prediksi = Nilai_Dasar (base_value) + Σ kontribusi_tiap_fitur

        - Jika `shap_contribution > 0` -> Fitur tersebut **MENAIKKAN RISIKO** fraud.
        - Jika `shap_contribution < 0` -> Fitur tersebut **MENURUNKAN RISIKO** fraud.

        Args:
            X_single_row_df: DataFrame tepat 1 baris transaksi.
            top_k: Jumlah faktor paling berpengaruh yang ingin ditampilkan.

        Returns:
            List dictionary berisi nama fitur, nilai asli, skor SHAP, dan arah dampak.
        """
        if self.lgbm_model is None:
            raise RuntimeError("Model LightGBM belum dilatih!")

        # Shape hasil: [1, n_features + 1]; elemen terakhir adalah `base_value`
        contrib = self.lgbm_model.booster_.predict(X_single_row_df, pred_contrib=True)
        feature_contribs = contrib[0, :-1]
        feature_vals = X_single_row_df.iloc[0].to_numpy()

        explanations: List[Dict[str, Any]] = []
        for idx, name in enumerate(self.feature_names):
            shap_val = float(feature_contribs[idx])
            explanations.append({
                "feature": name,
                "value": round(float(feature_vals[idx]), 4),
                "shap_contribution": round(shap_val, 4),
                "direction": (
                    "MENAIKKAN_RISIKO" if shap_val >= 0 else "MENURUNKAN_RISIKO"
                ),
            })

        # Urutkan berdasarkan besar dampak absolut (paling kuat di urutan paling atas)
        explanations.sort(key=lambda item: abs(item["shap_contribution"]), reverse=True)
        return explanations[:top_k]
