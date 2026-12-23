"""
================================================================================
MODUL 3 (PILAR 2 - MODERN DEEP LEARNING): PYTORCH FT-TRANSFORMER
================================================================================
Mengapa kita memakai **FT-Transformer (Feature Tokenizer + Transformer)**,
bukan sekadar MLP/Neural Network biasa dari tahun 2012?
--------------------------------------------------------------------------------
Diperkenalkan oleh tim riset Yandex (*Gorishniy et al., NeurIPS*), FT-Transformer
mengadaptasi arsitektur **Transformer** — teknologi yang sama di balik ChatGPT,
Gemini, dan BERT — agar dapat bekerja luar biasa baik pada **data tabel perusahaan**!

Analogi Sederhana Cara Kerja FT-Transformer:
--------------------------------------------------------------------------------
Di ChatGPT, sebuah kalimat dipecah menjadi **token kata**, lalu setiap kata saling
"mengobrol" lewat **Self-Attention** untuk memahami konteks.
Di FT-Transformer:
1. Setiap **kolom tabel** (`amount_idr`, `ip_risk_score`, `device_os`, dll.) diubah
   menjadi sebuah **token vektor** berdimensi `d_model` (misal 48 angka).
2. Kita menambahkan 1 token khusus bernama **`[CLS]`** (seperti "Ketua Rapat").
3. Lewat **Multi-Head Self-Attention**, token `[CLS]` dan semua token fitur saling
   berdiskusi: *"Eh, nominalnya memang agak tinggi, TAPI lihat nih — IP-nya VPN dan
   HP-nya Emulator di jam 02:30 pagi!"*
4. Di lapisan terakhir, token **`[CLS]`** merangkum seluruh diskusi menjadi 1 keputusan:
   **seberapa besar peluang transaksi ini adalah fraud (`logit`)**.

Keunggulan di Perusahaan (seperti Pinterest, Meta, Grab, ByteDance, Bank Modern):
- Menangkap **interaksi halus lintas banyak fitur sekaligus** (non-linear smooth).
- Menghasilkan **Attention Map** sehingga kita bisa mengintip fitur mana yang paling
  diperhatikan oleh otak Deep Learning saat memutuskan!
- Setiap operasi di bawah dilengkapi catatan dimensi tensor (`# Shape: [B, T, D]`)
  agar kamu bisa mengikuti aliran data secara visual tanpa bingung:
    - `B` = Batch size (jumlah transaksi diproses bersamaan)
    - `T` = Token length (`1 [CLS]` + `n_num` + `n_cat`)
    - `D` = Embedding dimension (`d_model`)
================================================================================
"""

from __future__ import annotations

import copy
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.utils.data import DataLoader, TensorDataset


# ------------------------------------------------------------------------------
# 1. FEATURE TOKENIZER: Mengubah Kolom Tabel menjadi "Kata/Token" AI
# ------------------------------------------------------------------------------
class FeatureTokenizer(nn.Module):
    """
    Mengubah input tabel campuran (angka kontinu + kategori teks/ID) menjadi
    barisan vektor embedding seragam `[B, 1 + n_num + n_cat, D]`.

    Analogi:
    - 1 angka tunggal (misal `ip_risk_score = 0.91`) itu terlalu "sempit" untuk
      jaringan Transformer.
    - Dengan mengalikannya dengan bobot belajar `W_num` + bias `b_num`, angka itu
      dimegarkan menjadi 1 vektor kaya makna berisi `d_model` (48) nilai!
    """

    def __init__(
        self,
        n_num_features: int,
        cat_cardinalities: List[int],
        d_model: int = 48,
    ) -> None:
        super().__init__()
        self.n_num_features = n_num_features
        self.n_cat_features = len(cat_cardinalities)
        self.d_model = d_model

        # Parameter khusus untuk fitur numerik (1 pasangan vektor W dan b per kolom)
        # Shape: [n_num, d_model]
        self.num_weight = nn.Parameter(torch.empty(n_num_features, d_model))
        self.num_bias = nn.Parameter(torch.zeros(n_num_features, d_model))
        nn.init.xavier_uniform_(self.num_weight)

        # Tabel Embedding untuk setiap fitur kategori (persis kamus kata di NLP!)
        # Ingat: indeks 0 selalu dipakai untuk kategori tak dikenal `<UNK>`.
        self.cat_embeddings = nn.ModuleList(
            [nn.Embedding(num_embeddings=card, embedding_dim=d_model) for card in cat_cardinalities]
        )

        # Token [CLS] (Classification Token / "Ketua Rapat") yang nilainya ikut belajar
        # Shape: [1, 1, d_model]
        self.cls_token = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.cls_token, mean=0.0, std=0.02)

    def forward(self, x_num: torch.Tensor, x_cat: torch.Tensor) -> torch.Tensor:
        """
        Args:
            x_num: Tensor numerik yang sudah di-standardisasi. Shape: `[B, n_num]`
            x_cat: Tensor ID integer kategori.                 Shape: `[B, n_cat]`

        Returns:
            Barisan token siap masuk Transformer. Shape: `[B, 1 + n_num + n_cat, d_model]`
        """
        batch_size = x_num.size(0)

        # --- A. Tokenisasi Fitur Numerik ---
        # `x_num.unsqueeze(-1)` -> Shape: [B, n_num, 1]
        # Dikalikan `num_weight` [n_num, D] (broadcasting) -> Shape: [B, n_num, D]
        num_tokens = x_num.unsqueeze(-1) * self.num_weight.unsqueeze(0) + self.num_bias.unsqueeze(0)

        # --- B. Tokenisasi Fitur Kategorikal ---
        if self.n_cat_features > 0:
            # Setiap kolom i diubah oleh Embedding table-nya sendiri -> [B, D]
            cat_token_list = [emb(x_cat[:, i]) for i, emb in enumerate(self.cat_embeddings)]
            # Tumpuk sepanjang dimensi token -> Shape: [B, n_cat, D]
            cat_tokens = torch.stack(cat_token_list, dim=1)
        else:
            cat_tokens = num_tokens.new_empty((batch_size, 0, self.d_model))

        # --- C. Sisipkan Token [CLS] di Posisi Paling Depan (indeks 0) ---
        # Expand [1, 1, D] -> [B, 1, D] tanpa menyalin memori berlebih
        cls_tokens = self.cls_token.expand(batch_size, -1, -1)

        # Gabungkan semua token sepanjang dimensi T (dim=1)
        # Hasil akhir Shape: [B, 1 + n_num + n_cat, D]
        tokens = torch.cat([cls_tokens, num_tokens, cat_tokens], dim=1)
        return tokens


# ------------------------------------------------------------------------------
# 2. PRE-NORM TRANSFORMER ENCODER BLOCK (Arsitektur Modern ala LLM)
# ------------------------------------------------------------------------------
class FTTransformerBlock(nn.Module):
    """
    Satu lapis (layer) **Pre-Norm Transformer Encoder**.

    Kenapa **Pre-Norm** (`LayerNorm` SEBELUM Attention & FFN)?
    Ini adalah teknik modern yang dipakai di hampir semua LLM terkini (seperti
    Llama, GPT modern, Gemini) karena membuat pelatihan jauh lebih stabil!

    Mengapa ada **Residual Connection** (`x = x + ...`)?
    Anggap ini sebagai **"Jalur Tol Informasi / Jalan Pintas"**. Tanpa jalur tol,
    sinyal belajar (gradien) bisa menghilang saat melewati banyak layer jaringan dalam.
    """

    def __init__(
        self,
        d_model: int = 48,
        n_heads: int = 4,
        ffn_mult: int = 2,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(d_model)
        # Multi-Head Self-Attention: beberapa "sudut pandang" fokus berjalan paralel
        self.attn = nn.MultiheadAttention(
            embed_dim=d_model,
            num_heads=n_heads,
            dropout=dropout,
            batch_first=True,  # Agar urutan dimensi tetap [Batch, Token, Dim]
        )
        self.dropout1 = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        # Feed-Forward Network (FFN): memproses ulang informasi hasil diskusi Attention
        hidden_dim = d_model * ffn_mult
        self.ffn = nn.Sequential(
            nn.Linear(d_model, hidden_dim),
            nn.GELU(),  # Aktivasi modern yang lebih halus dari ReLU (dipakai BERT/GPT)
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, d_model),
            nn.Dropout(dropout),
        )

    def forward(
        self,
        x: torch.Tensor,
        need_weights: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor | None]:
        """
        Args:
            x:            Shape `[B, T, D]`
            need_weights: Jika True, kembalikan peta bobot Attention untuk XAI.
        """
        # Sub-blok 1: Pre-Norm -> Self-Attention -> Residual Shortcut
        x_norm = self.norm1(x)
        attn_out, attn_weights = self.attn(
            query=x_norm,
            key=x_norm,
            value=x_norm,
            need_weights=need_weights,
            average_attn_weights=True,  # Rata-ratakan antar head -> Shape: [B, T, T]
        )
        x = x + self.dropout1(attn_out)

        # Sub-blok 2: Pre-Norm -> Feed-Forward Network -> Residual Shortcut
        x = x + self.ffn(self.norm2(x))
        return x, attn_weights


# ------------------------------------------------------------------------------
# 3. MODEL UTAMA: FT-TRANSFORMER CLASSIFIER
# ------------------------------------------------------------------------------
class FTTransformerClassifier(nn.Module):
    """
    Model Deep Learning utuh:
    `Input Tabel` -> `FeatureTokenizer` -> `N × FTTransformerBlock`
                  -> `Ambil Token [CLS]` -> `LayerNorm` -> `Linear Head` -> `Logit`
    """

    def __init__(
        self,
        n_num_features: int,
        cat_cardinalities: List[int],
        d_model: int = 48,
        n_heads: int = 4,
        n_layers: int = 2,
        ffn_mult: int = 2,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.config: Dict[str, Any] = {
            "n_num_features": n_num_features,
            "cat_cardinalities": list(cat_cardinalities),
            "d_model": d_model,
            "n_heads": n_heads,
            "n_layers": n_layers,
            "ffn_mult": ffn_mult,
            "dropout": dropout,
        }

        self.tokenizer = FeatureTokenizer(
            n_num_features=n_num_features,
            cat_cardinalities=cat_cardinalities,
            d_model=d_model,
        )
        self.blocks = nn.ModuleList(
            [
                FTTransformerBlock(
                    d_model=d_model,
                    n_heads=n_heads,
                    ffn_mult=ffn_mult,
                    dropout=dropout,
                )
                for _ in range(n_layers)
            ]
        )
        self.head_norm = nn.LayerNorm(d_model)
        # Mengeluarkan 1 skor mentah (logit) sebelum Sigmoid
        self.head_linear = nn.Linear(d_model, 1)

    def forward(
        self,
        x_num: torch.Tensor,
        x_cat: torch.Tensor,
        return_attention: bool = False,
    ) -> torch.Tensor | Tuple[torch.Tensor, torch.Tensor]:
        """
        Args:
            x_num:            Shape `[B, n_num]`
            x_cat:            Shape `[B, n_cat]`
            return_attention: Jika True, kembalikan `(logits, last_attn_weights)`

        Returns:
            `logits` ber-shape `[B, 1]` (atau tuple dengan `last_attn_weights` `[B, T, T]`).
        """
        # 1. Ubah tabel menjadi barisan token -> Shape: [B, 1 + n_num + n_cat, D]
        x = self.tokenizer(x_num, x_cat)

        # 2. Alirkan melewati setiap lapisan Transformer Encoder
        last_attn: torch.Tensor | None = None
        for layer_idx, block in enumerate(self.blocks):
            want_weights = return_attention and (layer_idx == len(self.blocks) - 1)
            x, attn_w = block(x, need_weights=want_weights)
            if want_weights:
                last_attn = attn_w

        # 3. Ambil HANYA token [CLS] di indeks 0 sebagai rangkuman seluruh fitur
        #    Shape: [B, D]
        cls_summary = self.head_norm(x[:, 0, :])

        # 4. Proyeksi menjadi 1 skor logit risiko fraud -> Shape: [B, 1]
        logits = self.head_linear(cls_summary)

        if return_attention:
            assert last_attn is not None
            return logits, last_attn
        return logits


# ------------------------------------------------------------------------------
# 4. TRAINING & INFERENCE ENGINE (MODERN PYTORCH RECIPE)
# ------------------------------------------------------------------------------
class FTTransformerWrapper:
    """
    Membungkus siklus hidup lengkap model PyTorch `FT-Transformer`:
    - Training dengan resep modern (`BCEWithLogitsLoss`, `AdamW`,
      `CosineAnnealingLR`, Gradient Clipping, Early Stopping).
    - Inferensi cepat tanpa menghitung gradien (`torch.no_grad()`).
    - Explainable AI lewat `[CLS]` Attention Map.
    - Penyimpanan & pemuatan bobot model (`.pt`) yang aman & portabel.
    """

    def __init__(
        self,
        d_model: int = 48,
        n_heads: int = 4,
        n_layers: int = 2,
        dropout: float = 0.15,
        lr: float = 2e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 256,
        epochs: int = 18,
        patience: int = 5,
        random_state: int = 42,
        device: str | None = None,
    ) -> None:
        self.d_model = d_model
        self.n_heads = n_heads
        self.n_layers = n_layers
        self.dropout = dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience
        self.random_state = random_state

        # Otomatis gunakan GPU (CUDA) jika tersedia, atau CPU jika di laptop/container
        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model: FTTransformerClassifier | None = None
        self.history: List[Dict[str, float]] = []

    def _set_seed(self) -> None:
        """Mengunci random seed agar hasil training dapat diulang (reproducible)."""
        torch.manual_seed(self.random_state)
        np.random.seed(self.random_state)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(self.random_state)

    def fit(
        self,
        X_num_train: np.ndarray,
        X_cat_train: np.ndarray,
        y_train: np.ndarray,
        X_num_val: np.ndarray,
        X_cat_val: np.ndarray,
        y_val: np.ndarray,
        cat_cardinalities: List[int],
        verbose: bool = True,
    ) -> "FTTransformerWrapper":
        """
        Melatih FT-Transformer dengan pemantauan Validation ROC-AUC & PR-AUC.
        Bobot model terbaik selama training otomatis dikembalikan (Best Checkpoint!).
        """
        self._set_seed()

        # Inisialisasi arsitektur model
        self.model = FTTransformerClassifier(
            n_num_features=X_num_train.shape[1],
            cat_cardinalities=cat_cardinalities,
            d_model=self.d_model,
            n_heads=self.n_heads,
            n_layers=self.n_layers,
            dropout=self.dropout,
        ).to(self.device)

        # Bungkus array NumPy menjadi TensorDataset & DataLoader (pembagi mini-batch)
        train_ds = TensorDataset(
            torch.tensor(X_num_train, dtype=torch.float32),
            torch.tensor(X_cat_train, dtype=torch.long),
            torch.tensor(y_train, dtype=torch.float32).unsqueeze(-1),
        )
        train_loader = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True)

        # Penyeimbang kelas timpang (seperti scale_pos_weight di GBDT)
        # Kita pakai akar kuadrat rasio agar probabilitas Deep Learning tetap terkalibrasi baik
        pos_count = max(float(np.sum(y_train == 1)), 1.0)
        neg_count = float(np.sum(y_train == 0))
        pos_weight_val = float(np.sqrt(neg_count / pos_count))
        pos_weight = torch.tensor([pos_weight_val], dtype=torch.float32, device=self.device)

        # Kenapa BCEWithLogitsLoss (bukan Sigmoid + BCELoss)?
        # Karena menggabungkan Sigmoid dan Log ke dalam satu rumus secara numerik jauh
        # lebih stabil dan mencegah nilai `NaN` (overflow/underflow).
        criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

        # AdamW: Optimizer standar emas era modern (memisahkan Weight Decay dari gradien)
        optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.lr,
            weight_decay=self.weight_decay,
        )

        # CosineAnnealingLR: menurunkan learning rate perlahan membentuk kurva kosinus
        # agar model mendarat mulus di titik error terendah.
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=self.epochs, eta_min=self.lr * 0.05
        )

        best_score = -1.0
        best_state = copy.deepcopy(self.model.state_dict())
        epochs_without_improve = 0
        self.history = []

        for epoch in range(1, self.epochs + 1):
            # --- FASE 1: TRAINING ---
            self.model.train()
            running_loss = 0.0
            n_batches = 0

            for batch_num, batch_cat, batch_y in train_loader:
                batch_num = batch_num.to(self.device)
                batch_cat = batch_cat.to(self.device)
                batch_y = batch_y.to(self.device)

                optimizer.zero_grad()                      # 1. Bersihkan gradien lama
                logits = self.model(batch_num, batch_cat)  # 2. Forward pass (tebak risiko)
                loss = criterion(logits, batch_y)          # 3. Hitung seberapa meleset
                loss.backward()                            # 4. Backpropagation (cari arah perbaikan)

                # 5. Gradient Clipping: cegah lonjakan gradien ekstrem (exploding gradients)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)

                optimizer.step()                           # 6. Perbarui bobot neural network
                running_loss += float(loss.item())
                n_batches += 1

            scheduler.step()
            avg_loss = running_loss / max(n_batches, 1)

            # --- FASE 2: EVALUASI PADA DATA VALIDASI ---
            val_probs = self.predict_proba(X_num_val, X_cat_val)
            val_auc = float(roc_auc_score(y_val, val_probs))
            val_pr_auc = float(average_precision_score(y_val, val_probs))
            # Gabungkan PR-AUC dan ROC-AUC untuk memilih checkpoint terbaik
            selection_score = 0.5 * val_auc + 0.5 * val_pr_auc

            self.history.append({
                "epoch": float(epoch),
                "train_loss": avg_loss,
                "val_roc_auc": val_auc,
                "val_pr_auc": val_pr_auc,
            })

            if verbose and (epoch == 1 or epoch % 3 == 0 or epoch == self.epochs):
                print(
                    f"   [Epoch {epoch:02d}/{self.epochs:02d}] "
                    f"Loss: {avg_loss:.4f} | Val ROC-AUC: {val_auc:.4f} | Val PR-AUC: {val_pr_auc:.4f}"
                )

            # Simpan snapshot bobot terbaik (Early Stopping Checkpointing)
            if selection_score > best_score:
                best_score = selection_score
                best_state = copy.deepcopy(self.model.state_dict())
                epochs_without_improve = 0
            else:
                epochs_without_improve += 1
                if epochs_without_improve >= self.patience:
                    if verbose:
                        print(f"   -> Early Stopping di epoch {epoch} (tidak membaik {self.patience} epoch).")
                    break

        # Kembalikan model ke titik performa terbaiknya!
        self.model.load_state_dict(best_state)
        self.model.eval()
        return self

    def predict_proba(self, X_num: np.ndarray, X_cat: np.ndarray) -> np.ndarray:
        """
        Menghitung probabilitas fraud (0.0 .. 1.0) secara efisien.
        - `model.eval()` mematikan Dropout agar prediksi konsisten & deterministik.
        - `torch.no_grad()` mematikan pelacakan gradien agar hemat RAM & 2x lebih cepat.
        """
        if self.model is None:
            raise RuntimeError("Model FT-Transformer belum dilatih! Panggil .fit() dulu.")

        self.model.eval()
        probs_list: List[np.ndarray] = []

        n_samples = X_num.shape[0]
        with torch.no_grad():
            for start in range(0, n_samples, 1024):
                end = min(start + 1024, n_samples)
                t_num = torch.tensor(X_num[start:end], dtype=torch.float32, device=self.device)
                t_cat = torch.tensor(X_cat[start:end], dtype=torch.long, device=self.device)
                logits = self.model(t_num, t_cat)
                # Ubah skor logit menjadi probabilitas (0..1) memakai Sigmoid
                probs = torch.sigmoid(logits).squeeze(-1).cpu().numpy()
                probs_list.append(np.atleast_1d(probs))

        return np.concatenate(probs_list, axis=0)

    def explain_attention(
        self,
        X_num_single: np.ndarray,
        X_cat_single: np.ndarray,
        feature_names: List[str],
        top_k: int = 4,
    ) -> List[Dict[str, Any]]:
        """
        Mengintip "Perhatian" (Self-Attention) model Deep Learning pada 1 transaksi!

        Cara kerjanya:
        Kita mengambil baris indeks `0` (token `[CLS]`) pada matriks perhatian
        lapisan Transformer terakhir, lalu melihat seberapa besar porsi perhatian
        `[CLS]` terhadap setiap fitur (`1..end`). Total bobot dinormalisasi ke 100%.

        Returns:
            List dictionary `{feature, attention_weight, attention_pct}` berurut terbesar.
        """
        if self.model is None:
            raise RuntimeError("Model FT-Transformer belum dilatih!")

        self.model.eval()
        with torch.no_grad():
            t_num = torch.tensor(X_num_single[:1], dtype=torch.float32, device=self.device)
            t_cat = torch.tensor(X_cat_single[:1], dtype=torch.long, device=self.device)
            _, attn_weights = self.model(t_num, t_cat, return_attention=True)

            # attn_weights ber-shape [Batch=1, T, T]
            # Ambil perhatian dari token [CLS] (baris 0) ke semua token fitur (kolom 1 dst.)
            cls_to_features = attn_weights[0, 0, 1:].cpu().numpy()

        # Normalisasi agar jumlah seluruh fitur menjadi tepat 1.0 (100%)
        total = float(np.sum(cls_to_features))
        if total > 0:
            cls_to_features = cls_to_features / total

        results: List[Dict[str, Any]] = []
        for idx, name in enumerate(feature_names):
            w = float(cls_to_features[idx])
            results.append({
                "feature": name,
                "attention_weight": round(w, 4),
                "attention_pct": round(w * 100.0, 2),
            })

        results.sort(key=lambda item: item["attention_weight"], reverse=True)
        return results[:top_k]

    def save_checkpoint(self, path: str) -> None:
        """Menyimpan konfigurasi arsitektur + bobot tensor PyTorch ke file `.pt`."""
        if self.model is None:
            raise RuntimeError("Tidak ada model untuk disimpan.")
        checkpoint = {
            "config": self.model.config,
            "state_dict": self.model.state_dict(),
            "history": self.history,
        }
        torch.save(checkpoint, path)

    @classmethod
    def load_checkpoint(
        cls,
        path: str,
        device: str | None = None,
    ) -> "FTTransformerWrapper":
        """Memuat ulang model PyTorch FT-Transformer dari file `.pt` untuk produksi."""
        target_device = torch.device(
            device if device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
        )
        checkpoint = torch.load(path, map_location=target_device, weights_only=True)
        cfg = checkpoint["config"]

        wrapper = cls(
            d_model=cfg["d_model"],
            n_heads=cfg["n_heads"],
            n_layers=cfg["n_layers"],
            dropout=cfg["dropout"],
            device=str(target_device),
        )
        wrapper.model = FTTransformerClassifier(**cfg).to(target_device)
        wrapper.model.load_state_dict(checkpoint["state_dict"])
        wrapper.model.eval()
        wrapper.history = checkpoint.get("history", [])
        return wrapper
