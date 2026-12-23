"""
================================================================================
MODUL 1: DATA PIPELINE & FEATURE ENGINEERING BEBAS DATA LEAKAGE
================================================================================
Konsep Nyata di Perusahaan (Stripe Radar, PayPal, GoPay, ShopeePay, Bank Digital):
--------------------------------------------------------------------------------
Sebelum model AI sepintar apa pun bisa belajar, kualitas DATA dan FITUR jauh lebih
menentukan kesuksesan daripada sekadar mengganti algoritma.

Di dalam file ini kamu akan belajar 4 prinsip emas Data Science industri:
1. **Class Imbalance (Ketimpangan Kelas)**:
   Di dunia nyata, transaksi penipuan (fraud) itu langka — hanya sekitar 1%–6%
   dari total transaksi. Kita mensimulasikan ~5–6% fraud agar realistis.
2. **Domain Feature Engineering (Menciptakan Fitur dari Pengetahuan Bisnis)**:
   Mesin tidak otomatis tahu bahwa "jam 02:30 pagi itu rawan" atau "belanja Rp 10 juta
   padahal biasanya Rp 100 ribu itu aneh". Kita membantu model dengan fitur turunan
   cerdas seperti `amount_to_avg_ratio`, `hour_sin/hour_cos`, dan `combined_cyber_risk`.
3. **Cyclical Time Encoding (`sin` & `cos`)**:
   Mengubah jam 0..23 ke koordinat lingkaran agar AI paham jam 23:00 dan 00:00 itu
   bersebelahan (selisih 1 jam), BUKAN berjauhan (selisih 23 jam).
4. **Pencegahan Data Leakage (Kebocoran Data)**:
   Statistik seperti rata-rata & standar deviasi (`StandardScaler`) maupun kamus
   kategori WAJIB dihitung (`fit`) HANYA dari data LATIH (`train`). Data validasi
   (`val`) dan ujian (`test`) hanya boleh diubah (`transform`). Selain itu, kategori
   baru yang tidak pernah dilihat saat latihan otomatis dipetakan ke `<UNK>` (indeks 0)
   agar aplikasi di produksi tidak crash!
================================================================================
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ------------------------------------------------------------------------------
# DEFINISI SKEMA KOLOM (Single Source of Truth)
# ------------------------------------------------------------------------------
# Menyimpan daftar nama kolom di satu tempat mencegah bug "nama kolom tertukar"
# antara proses training, testing, dan API produksi.

RAW_NUMERIC_COLS: List[str] = [
    "amount_idr",             # Nominal transaksi saat ini (Rupiah)
    "avg_user_amount_idr",    # Rata-rata nominal belanja historis pengguna (Rupiah)
    "tx_count_1h",            # Velocity: berapa kali transaksi dalam 1 jam terakhir
    "distance_from_home_km",  # Jarak lokasi transaksi dari rumah biasa pengguna (km)
    "device_trust_score",     # Skor kepercayaan perangkat (0.0 = HP baru/asing, 1.0 = HP lama)
    "account_age_days",       # Umur akun pengguna sejak mendaftar (hari)
    "hour_of_day",            # Jam terjadinya transaksi (0 sampai 23 WIB)
    "ip_risk_score",          # Risiko alamat IP (0.0 = jaringan rumah, 1.0 = VPN/Proxy/Botnet)
]

# Fitur hasil rekayasa bisnis (Domain Feature Engineering)
ENGINEERED_NUMERIC_COLS: List[str] = [
    "amount_to_avg_ratio",    # Rasio lonjakan belanja (nominal sekarang / rata-rata)
    "log_amount_idr",         # Skala logaritma agar angka jutaan tidak mendominasi ratusan ribu
    "is_late_night",          # Penanda jam rawan kejahatan siber (01:00 - 04:00 WIB)
    "hour_sin",               # Koordinat sinus jam (agar 23:00 dekat dengan 00:00)
    "hour_cos",               # Koordinat cosinus jam (pasangan wajib hour_sin)
    "combined_cyber_risk",    # Perkalian risiko IP & ketidakpercayaan perangkat
]

ALL_NUMERIC_COLS: List[str] = RAW_NUMERIC_COLS + ENGINEERED_NUMERIC_COLS

CATEGORICAL_COLS: List[str] = [
    "payment_method",         # Metode pembayaran (QRIS, Kartu Kredit, PayLater, dll.)
    "merchant_category",      # Kategori toko/merchant (Makanan, Voucher Digital, Crypto, dll.)
    "device_os",              # Sistem operasi perangkat (Android, iOS, Web, Emulator)
]

# Daftar nilai kategori valid yang dikenal sistem saat pembuatan data sintetis
PAYMENT_METHODS = ["QRIS", "VIRTUAL_ACCOUNT", "CREDIT_CARD", "E_WALLET", "PAYLATER"]
MERCHANT_CATEGORIES = [
    "FOOD_BEVERAGE",
    "ELECTRONICS",
    "DIGITAL_VOUCHER",
    "CRYPTO_FX",
    "FASHION",
    "TRAVEL",
]
DEVICE_OS_LIST = ["ANDROID", "IOS", "WEB_DESKTOP", "EMULATOR"]

TARGET_COL = "is_fraud"


# ------------------------------------------------------------------------------
# 1. GENERATOR DATA TRANSAKSI FINTECH REALISTIS
# ------------------------------------------------------------------------------
def generate_fintech_transactions(
    n_samples: int = 12000,
    seed: int = 42,
) -> pd.DataFrame:
    """
    Membuat dataset simulasi transaksi Fintech Indonesia yang realistis.

    Mengapa pakai data simulasi?
    - Data transaksi bank asli bersifat sangat rahasia (dilindungi UU PDP).
    - Dengan generator yang realistis ini, kita bisa memahami *kenapa* suatu
      transaksi disebut fraud dan membuktikan keunggulan gabungan ML + DL!

    Pola fraud dirancang menyerupai dunia nyata (2 jenis pola):
    - **Pola Tajam (Rule-like / Axis-aligned)**: sangat disukai model Pohon
      seperti LightGBM & XGBoost (contoh: `tx_count_1h >= 5` + `EMULATOR` /
      `DIGITAL_VOUCHER`).
    - **Pola Interaksi Halus Multi-Fitur (Smooth Non-Linear Interaction)**:
      sangat disukai model Deep Learning `FT-Transformer` karena mekanisme
      Self-Attention-nya mampu membaca hubungan lintas banyak kolom sekaligus
      (contoh: lonjakan belanja × risiko IP × HP asing × gelombang jam malam
      × kombinasi `CREDIT_CARD`/`PAYLATER` dengan `CRYPTO_FX`).

    Args:
        n_samples: Jumlah total transaksi yang dibuat (default 12.000 baris).
        seed: Angka acak tetap agar hasil eksperimen selalu sama (reproducible).

    Returns:
        DataFrame Pandas berisi 8 fitur numerik mentah, 3 kategori, dan 1 label `is_fraud`.
    """
    rng = np.random.default_rng(seed)

    # --- A. Generate Fitur Numerik Dasar ---
    # Rata-rata nominal belanja user: distribusi log-normal (mayoritas puluhan-ratusan ribu)
    avg_user_amount_idr = np.clip(
        rng.lognormal(mean=11.9, sigma=0.75, size=n_samples), 25_000, 5_000_000
    )
    # Nominal transaksi biasanya mirip rata-rata user, tapi sesekali melonjak tajam
    spend_multiplier = np.exp(rng.normal(loc=0.0, scale=0.65, size=n_samples))
    # 7% transaksi sengaja punya lonjakan besar (misal belanja gadget atau percobaan fraud)
    spike_mask = rng.random(n_samples) < 0.07
    spend_multiplier[spike_mask] *= rng.uniform(3.0, 12.0, size=spike_mask.sum())
    amount_idr = np.clip(avg_user_amount_idr * spend_multiplier, 15_000, 50_000_000)

    # Velocity: frekuensi transaksi dalam 1 jam (mayoritas 1-2x, penipu sering "spam")
    tx_count_1h = np.clip(rng.poisson(lam=1.3, size=n_samples), 1, 15)
    burst_mask = rng.random(n_samples) < 0.06
    tx_count_1h[burst_mask] = rng.integers(4, 12, size=burst_mask.sum())

    # Jarak transaksi dari lokasi rumah (distribusi eksponensial: biasanya dekat rumah)
    distance_from_home_km = np.clip(
        rng.exponential(scale=12.0, size=n_samples), 0.1, 1500.0
    )
    far_mask = rng.random(n_samples) < 0.05
    distance_from_home_km[far_mask] = rng.uniform(150.0, 1200.0, size=far_mask.sum())

    # Skor kepercayaan perangkat (mayoritas HP lama yang terpercaya ~0.7-0.98)
    device_trust_score = np.clip(rng.beta(a=5.0, b=1.8, size=n_samples), 0.01, 0.99)
    # Skor risiko IP (mayoritas IP residensial bersih ~0.05-0.35)
    ip_risk_score = np.clip(rng.beta(a=1.6, b=5.0, size=n_samples), 0.01, 0.99)

    # Umur akun (hari): dari akun baru berumur 1 hari hingga akun loyal 4 tahun
    account_age_days = np.clip(rng.exponential(scale=360.0, size=n_samples), 1, 1800)

    # Jam transaksi (0..23 WIB) — lebih ramai di siang/sore, lebih sepi dini hari
    hour_probs = np.array([
        0.015, 0.010, 0.008, 0.008, 0.010, 0.018,  # 00-05
        0.030, 0.045, 0.055, 0.060, 0.062, 0.065,  # 06-11
        0.070, 0.065, 0.058, 0.056, 0.058, 0.065,  # 12-17
        0.072, 0.070, 0.055, 0.040, 0.030, 0.025,  # 18-23
    ])
    hour_probs = hour_probs / hour_probs.sum()
    hour_of_day = rng.choice(np.arange(24), size=n_samples, p=hour_probs)

    # --- B. Generate Fitur Kategorikal ---
    payment_method = rng.choice(
        PAYMENT_METHODS, size=n_samples, p=[0.30, 0.18, 0.17, 0.22, 0.13]
    )
    merchant_category = rng.choice(
        MERCHANT_CATEGORIES, size=n_samples, p=[0.30, 0.18, 0.15, 0.07, 0.18, 0.12]
    )
    device_os = rng.choice(
        DEVICE_OS_LIST, size=n_samples, p=[0.56, 0.28, 0.12, 0.04]
    )

    # --- B2. Simulasikan Pola Serangan Terkoordinasi (Account Takeover / Bot) ---
    # Di dunia nyata, penipu jarang hanya punya 1 ciri aneh saja — biasanya
    # beberapa sinyal muncul bersamaan (HP baru + VPN + nominal melonjak + malam hari).
    ato_mask = rng.random(n_samples) < 0.045
    device_trust_score[ato_mask] = rng.uniform(0.02, 0.42, size=ato_mask.sum())
    ip_risk_score[ato_mask] = rng.uniform(0.42, 0.98, size=ato_mask.sum())
    amount_idr[ato_mask] = np.clip(
        avg_user_amount_idr[ato_mask] * rng.uniform(2.5, 14.0, size=ato_mask.sum()),
        150_000,
        50_000_000,
    )
    tx_count_1h[ato_mask] = rng.integers(3, 12, size=ato_mask.sum())
    distance_from_home_km[ato_mask] = rng.uniform(40.0, 900.0, size=ato_mask.sum())
    hour_of_day[ato_mask] = rng.choice(
        np.array([0, 1, 2, 3, 4, 22, 23]), size=ato_mask.sum()
    )
    device_os[ato_mask] = rng.choice(
        ["ANDROID", "WEB_DESKTOP", "EMULATOR"],
        size=ato_mask.sum(),
        p=[0.25, 0.35, 0.40],
    )
    merchant_category[ato_mask] = rng.choice(
        ["ELECTRONICS", "DIGITAL_VOUCHER", "CRYPTO_FX"],
        size=ato_mask.sum(),
        p=[0.25, 0.40, 0.35],
    )
    payment_method[ato_mask] = rng.choice(
        ["CREDIT_CARD", "PAYLATER", "E_WALLET"],
        size=ato_mask.sum(),
        p=[0.45, 0.35, 0.20],
    )

    # --- C. Hitung "Log-Odds" Risiko Fraud Sebenarnya (Ground Truth) ---
    # Analogi: kita membuat "hukum alam rahasia" penipuan yang kemudian harus
    # ditemukan sendiri oleh LightGBM, XGBoost, dan PyTorch FT-Transformer.
    ratio = amount_idr / (avg_user_amount_idr + 1.0)
    log_ratio = np.log1p(ratio)
    untrust = 1.0 - device_trust_score
    cyber_risk = ip_risk_score * untrust

    # Gelombang waktu dini hari (puncak risiko sekitar jam 02:30 WIB)
    night_wave = 0.5 * (1.0 + np.cos(2.0 * np.pi * (hour_of_day - 2.5) / 24.0))

    # Mulai dari baseline intercept negatif agar proporsi fraud realistis (~6%)
    risk_logit = np.full(n_samples, -8.25, dtype=np.float64)

    # 1) Pola Halus Multi-Fitur (Keunggulan utama Deep Learning / Self-Attention)
    risk_logit += 2.30 * log_ratio * (0.40 + 2.20 * cyber_risk)
    risk_logit += 5.80 * cyber_risk * (0.60 + 1.25 * night_wave)
    risk_logit += 1.25 * np.log1p(distance_from_home_km / 20.0) * untrust
    risk_logit += 1.35 * (1.0 / (1.0 + account_age_days / 45.0)) * (0.40 + ip_risk_score)
    risk_logit += 0.85 * np.log1p(tx_count_1h)

    # 2) Pola Aturan Tajam / Ambang Batas (Keunggulan utama GBDT / Pohon Keputusan)
    # Contoh: "Spam transaksi >= 5x dalam sejam untuk Voucher Digital"
    high_velocity_voucher = (tx_count_1h >= 5) & (merchant_category == "DIGITAL_VOUCHER")
    risk_logit += 3.80 * high_velocity_voucher.astype(float)

    # Contoh: "Emulator + IP mencurigakan + nominal >= Rp 1 juta"
    emulator_attack = (
        (device_os == "EMULATOR") & (ip_risk_score > 0.35) & (amount_idr > 1_000_000)
    )
    risk_logit += 4.00 * emulator_attack.astype(float)

    # Contoh: "Pembayaran berisiko (Kartu Kredit/PayLater) + Crypto/Elektronik"
    high_risk_combo = np.isin(payment_method, ["CREDIT_CARD", "PAYLATER"]) & np.isin(
        merchant_category, ["CRYPTO_FX", "ELECTRONICS"]
    )
    risk_logit += 2.10 * high_risk_combo.astype(float)

    # Contoh: "Akun baru (< 21 hari) langsung belanja melonjak (> 2.5x)"
    new_account_takeover = (account_age_days < 21) & (ratio > 2.5)
    risk_logit += 2.50 * new_account_takeover.astype(float)

    # Faktor risiko tunggal per kategori
    risk_logit += np.where(device_os == "EMULATOR", 1.80, 0.0)
    risk_logit += np.where(merchant_category == "CRYPTO_FX", 1.00, 0.0)
    risk_logit += np.where(merchant_category == "FOOD_BEVERAGE", -0.90, 0.0)
    risk_logit += np.where(payment_method == "QRIS", -0.60, 0.0)

    # Tambahkan noise realistis (di dunia nyata ada transaksi aneh yang ternyata asli!)
    risk_logit += rng.normal(loc=0.0, scale=0.95, size=n_samples)

    # Fungsi Sigmoid: mengubah skor log-odds (-∞..+∞) menjadi probabilitas (0..1)
    fraud_prob = 1.0 / (1.0 + np.exp(-risk_logit))
    is_fraud = rng.binomial(n=1, p=fraud_prob).astype(np.int64)

    df = pd.DataFrame({
        "amount_idr": np.round(amount_idr, 0),
        "avg_user_amount_idr": np.round(avg_user_amount_idr, 0),
        "tx_count_1h": tx_count_1h.astype(int),
        "distance_from_home_km": np.round(distance_from_home_km, 2),
        "device_trust_score": np.round(device_trust_score, 4),
        "account_age_days": np.round(account_age_days, 1),
        "hour_of_day": hour_of_day.astype(int),
        "ip_risk_score": np.round(ip_risk_score, 4),
        "payment_method": payment_method,
        "merchant_category": merchant_category,
        "device_os": device_os,
        TARGET_COL: is_fraud,
    })
    return df


# ------------------------------------------------------------------------------
# 2. REKAYASA FITUR BISNIS (DOMAIN FEATURE ENGINEERING)
# ------------------------------------------------------------------------------
def engineer_domain_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Menambahkan 6 fitur turunan cerdas yang sering dipakai tim Fraud Fintech.

    Mengapa tidak langsung masukkan data mentah saja?
    Karena menggabungkan kolom yang relevan dari sisi logika bisnis membuat
    model belajar jauh lebih cepat, lebih akurat, dan lebih tahan noise!
    """
    out = df.copy()

    # 1. Rasio lonjakan belanja (Behavioral Spike Ratio)
    #    Contoh: beli Rp 5 juta padahal biasa Rp 250 ribu -> rasio = 20x lipat!
    #    Ditambah +1.0 agar tidak pernah terjadi pembagian dengan nol (ZeroDivisionError).
    out["amount_to_avg_ratio"] = out["amount_idr"] / (out["avg_user_amount_idr"] + 1.0)

    # 2. Transformasi Logaritma nominal uang
    #    Rp 15.000 s.d. Rp 50.000.000 punya rentang sangat lebar (heavy-tailed).
    #    `np.log1p(x)` = ln(1 + x) merapikan rentangnya agar stabil untuk Deep Learning.
    out["log_amount_idr"] = np.log1p(np.maximum(out["amount_idr"], 0.0))

    # 3. Penanda jam rawan kejahatan siber (01:00 - 04:00 WIB)
    out["is_late_night"] = (
        (out["hour_of_day"] >= 1) & (out["hour_of_day"] <= 4)
    ).astype(float)

    # 4 & 5. Cyclical Time Encoding (Koordinat Lingkaran Jam)
    #    Masalah jika memakai angka 0..23 mentah: AI mengira 23:00 dan 00:00 berjarak 23 jam.
    #    Solusi: petakan jam ke lingkaran 2*pi radian (seperti jarum jam dinding!).
    #    Dengan pasangan (sin, cos), jam 23:00 dan 00:00 punya jarak geometris yang sangat dekat.
    hour_angle = 2.0 * np.pi * out["hour_of_day"] / 24.0
    out["hour_sin"] = np.sin(hour_angle)
    out["hour_cos"] = np.cos(hour_angle)

    # 6. Interaksi risiko siber gabungan
    #    Jika IP berisiko tinggi (VPN/proxy) DAN HP tidak dipercaya, nilainya mendekati 1.0!
    out["combined_cyber_risk"] = out["ip_risk_score"] * (1.0 - out["device_trust_score"])

    return out


# ------------------------------------------------------------------------------
# 3. PEMBAGIAN DATA STRATIFIED (TRAIN / VAL / TEST)
# ------------------------------------------------------------------------------
def create_stratified_splits(
    df: pd.DataFrame,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Membagi dataset menjadi 3 bagian standar industri:
    - `train` (70%): untuk melatih parameter model AI.
    - `val`   (15%): untuk memantau Early Stopping & memilih ambang keputusan (threshold).
    - `test`  (15%): "brankas ujian akhir" yang baru dibuka sekali saat evaluasi.

    Mengapa WAJIB `stratify=df["is_fraud"]`?
    Karena transaksi fraud itu sedikit (~5-6%). Tanpa `stratify`, pembagian acak
    bisa membuat rasio fraud di train/val/test timpang atau bahkan terlalu sedikit!
    """
    df_train, df_temp = train_test_split(
        df,
        test_size=0.30,
        random_state=seed,
        stratify=df[TARGET_COL],
    )
    df_val, df_test = train_test_split(
        df_temp,
        test_size=0.50,  # 50% dari 30% = 15% total
        random_state=seed,
        stratify=df_temp[TARGET_COL],
    )
    return (
        df_train.reset_index(drop=True),
        df_val.reset_index(drop=True),
        df_test.reset_index(drop=True),
    )


# ------------------------------------------------------------------------------
# 4. PREPROCESSOR TERPADU (ML & DL) TANPA DATA LEAKAGE
# ------------------------------------------------------------------------------
@dataclass
class TabularFeaturePreprocessor:
    """
    Mengubah DataFrame transaksi mentah menjadi format siap konsumsi untuk:
    - **Machine Learning (`LightGBM` / `XGBoost`)** -> DataFrame numerik rapi.
    - **Deep Learning (`PyTorch FT-Transformer`)** -> Tuple `(X_num_scaled, X_cat_idx)`.

    Keamanan Produksi:
    - `.fit()` hanya dipanggil pada `df_train` (bebas Data Leakage!).
    - Setiap kolom kategori mencadangkan indeks `0` untuk `<UNK>` (Unknown).
      Jika suatu hari di produksi muncul metode pembayaran baru (misal `"BI_FAST"`),
      sistem tidak error `KeyError` melainkan memetakannya ke `<UNK>` dengan aman.
    """

    scaler: StandardScaler = field(default_factory=StandardScaler)
    cat_to_idx: Dict[str, Dict[str, int]] = field(default_factory=dict)
    cat_cardinalities: List[int] = field(default_factory=list)
    numeric_cols: List[str] = field(default_factory=lambda: list(ALL_NUMERIC_COLS))
    categorical_cols: List[str] = field(default_factory=lambda: list(CATEGORICAL_COLS))
    is_fitted: bool = False

    @property
    def feature_names(self) -> List[str]:
        """Urutan nama fitur konsisten untuk seluruh model dan penjelasan XAI."""
        return self.numeric_cols + self.categorical_cols

    def fit(self, df_train: pd.DataFrame) -> "TabularFeaturePreprocessor":
        """
        Mempelajari statistik normalisasi (mean, std) dan kamus kategori
        HANYA dari data latih (`df_train`).
        """
        df_feat = engineer_domain_features(df_train)

        # 1. Fit StandardScaler untuk mengubah fitur numerik ke mean=0, std=1
        #    Ini SANGAT penting untuk Deep Learning (PyTorch) agar gradien stabil.
        self.scaler.fit(df_feat[self.numeric_cols].astype(np.float32))

        # 2. Bangun kamus kategori: indeks 0 selalu disimpan untuk "<UNK>"
        self.cat_to_idx = {}
        self.cat_cardinalities = []
        for col in self.categorical_cols:
            unique_vals = sorted(df_feat[col].astype(str).unique().tolist())
            mapping = {"<UNK>": 0}
            for idx, val in enumerate(unique_vals, start=1):
                mapping[val] = idx
            self.cat_to_idx[col] = mapping
            # Kardinalitas = jumlah total ID valid (termasuk <UNK>)
            self.cat_cardinalities.append(len(mapping))

        self.is_fitted = True
        return self

    def _encode_categories(self, df_feat: pd.DataFrame) -> np.ndarray:
        """Mengubah kolom string kategori menjadi angka integer [N, n_cat]."""
        encoded_cols = []
        for col in self.categorical_cols:
            mapping = self.cat_to_idx[col]
            # Nilai yang tidak dikenal otomatis kembali ke 0 (<UNK>)
            col_ids = (
                df_feat[col]
                .astype(str)
                .map(lambda v: mapping.get(v, 0))
                .to_numpy(dtype=np.int64)
            )
            encoded_cols.append(col_ids)
        return np.column_stack(encoded_cols)

    def transform_for_ml(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Menghasilkan DataFrame siap pakai untuk `LightGBM` & `XGBoost`.
        Fitur numerik tetap pada skala aslinya agar nilai yang muncul di
        penjelasan bisnis (TreeSHAP) mudah dibaca manusia (misal Rupiah asli).
        """
        if not self.is_fitted:
            raise RuntimeError("Preprocessor belum di-fit! Panggil .fit(df_train) dulu.")

        df_feat = engineer_domain_features(df)
        X_ml = df_feat[self.numeric_cols].copy().astype(np.float64)
        cat_encoded = self._encode_categories(df_feat)

        for i, col in enumerate(self.categorical_cols):
            # Gunakan integer ID; LightGBM/XGBoost dapat memproses secara efisien
            X_ml[col] = cat_encoded[:, i].astype(np.int64)

        return X_ml[self.feature_names]

    def transform_for_dl(self, df: pd.DataFrame) -> Tuple[np.ndarray, np.ndarray]:
        """
        Menghasilkan sepasang array NumPy siap masuk ke tensor PyTorch `FT-Transformer`:
        - `X_num_scaled`: shape `[N, n_num]`, tipe `float32` (sudah dinormalisasi).
        - `X_cat_idx`:    shape `[N, n_cat]`, tipe `int64`   (ID embedding kategori).
        """
        if not self.is_fitted:
            raise RuntimeError("Preprocessor belum di-fit! Panggil .fit(df_train) dulu.")

        df_feat = engineer_domain_features(df)
        X_num_scaled = self.scaler.transform(
            df_feat[self.numeric_cols].astype(np.float32)
        ).astype(np.float32)
        X_cat_idx = self._encode_categories(df_feat)
        return X_num_scaled, X_cat_idx
