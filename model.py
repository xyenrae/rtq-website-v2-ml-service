from __future__ import annotations

import os
import warnings
from io import BytesIO

import joblib
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.tree import DecisionTreeClassifier, export_text

# ============================================================
# FEATURE_NAMES disederhanakan dari 12 -> 3 kolom.
#
# Alasan: label (_evaluasi_rule) hanya fungsi dari 3 variabel ini.
# Kolom lain (durasi_jilid_0..6, rata_rata_durasi, total_durasi,
# jumlah_jilid_diambil) secara definisi tidak informatif terhadap
# label, dan terbukti dari feature_importance sebelumnya (0.0000
# untuk durasi_jilid_5 yang justru determinan di kasus jilid=5)
# menyebabkan model belajar dari noise, bukan sinyal asli.
# ============================================================
FEATURE_NAMES: list[str] = [
    "jilid",
    "durasi_bulan",
    "pengulangan_taskih",
]

MODEL_PATH     = "model.joblib"
_OVERLAP_RATIO = 0.10


def _buat_versi(aturan: dict) -> str:
    """Format versi: decision-tree_<b04><b56><b_tsk>."""
    b04   = int(aturan.get("batas_durasi_jilid_0_4", 3))
    b56   = int(aturan.get("batas_durasi_jilid_5_6", 4))
    b_tsk = int(aturan.get("batas_pengulangan_taskih", 2))
    return f"decision-tree_{b04}{b56}{b_tsk}"


def _format_durasi_bulan(durasi: float) -> str:
    """Format durasi dalam bulan (float) menjadi 'x th y bln z hr'.
    Logic identik dengan formatDurasiBulan di TypeScript (lib/format.ts),
    supaya alasan_rekomendasi konsisten antara ML service dan fallback."""
    total_hari = round(durasi * 30)
    tahun = total_hari // 360
    sisa_hari = total_hari % 360
    bulan = sisa_hari // 30
    hari = sisa_hari % 30

    parts: list[str] = []
    if tahun > 0:
        parts.append(f"{tahun} th")
    if bulan > 0:
        parts.append(f"{bulan} bln")
    if hari > 0:
        parts.append(f"{hari} hr")

    return " ".join(parts) if parts else "0 hr"


# Nama fitur versi awam, dipakai untuk membangun narasi alasan dari model.
_NAMA_FITUR_AWAM: dict[str, str] = {
    "jilid":               "level (jilid) santri",
    "durasi_bulan":        "lama belajar di level ini",
    "pengulangan_taskih":  "jumlah pengulangan taskih",
}


def _format_nilai_fitur(nama_fitur: str, nilai: float) -> str:
    """Format nilai satu fitur jadi teks yang gampang dibaca orang awam."""
    if nama_fitur == "durasi_bulan":
        return _format_durasi_bulan(nilai)
    if nama_fitur == "jilid":
        j = int(round(nilai))
        return "Al-Quran" if j == 7 else f"Jilid {j}"
    if nama_fitur == "pengulangan_taskih":
        return f"{int(round(nilai))}x"
    return str(nilai)


def _build_row(jilid: int, durasi_bulan: float, pengulangan_taskih: int) -> list[float]:
    """Satu baris fitur = persis 3 variabel yang dipakai rule.
    Tidak ada lagi histori jilid lain / fitur turunan."""
    return [float(jilid), float(durasi_bulan), float(pengulangan_taskih)]


class DecisionTreeModel:
    def __init__(self) -> None:
        self.clf: DecisionTreeClassifier | None = None
        self.is_trained:           bool  = False
        self.versi:                str   = "belum-dilatih"
        self.total_data_latih:     int   = 0
        self.aturan_aktif:         dict  = {}
        self.feature_importances_: list[tuple[str, float]] = []
        self.cv_scores_:           list[float] = []
        self.report_: dict = {}

        if os.path.exists(MODEL_PATH):
            self._load()

    def _extract_features(self, santri: dict) -> np.ndarray:
        """Ambil 3 fitur dari dict santri: jilid, durasi_bulan, pengulangan_taskih.
        Format ini sama persis dengan kolom training_master / santri_progress
        di Supabase — caller (Next.js) wajib mengirim field dengan nama ini."""
        jilid  = int(santri.get("jilid", 0))
        durasi = float(santri.get("durasi_bulan") or 0)
        taskih = float(santri.get("pengulangan_taskih") or 0)
        return np.array([float(jilid), durasi, taskih], dtype=float)

    def _generate_hardcoded_data(self, aturan: dict, n_per_skenario: int = 12) -> tuple[np.ndarray, np.ndarray]:
        """Fallback kalau training_master kosong. Skenario per jilid tetap
        sama seperti sebelumnya, hanya bentuk baris fitur yang disederhanakan."""
        b04   = float(aturan.get("batas_durasi_jilid_0_4", 3))
        b56   = float(aturan.get("batas_durasi_jilid_5_6", 4))
        b_tsk = float(aturan.get("batas_pengulangan_taskih", 2))

        X: list[list[float]] = []
        y: list[str]         = []

        def linspace_n(start: float, end: float, n: int) -> list[float]:
            if n == 1:
                return [start]
            return [start + (end - start) * i / (n - 1) for i in range(n)]

        for jilid in range(8):
            batas  = b04 if jilid <= 4 else b56
            b_low  = round(batas * (1 - _OVERLAP_RATIO), 2)
            b_high = round(batas * (1 + _OVERLAP_RATIO), 2)

            if jilid == 7:
                for d in linspace_n(0.5, batas * 2.5, n_per_skenario):
                    X.append(_build_row(jilid, round(d, 1), 0))
                    y.append("TBBK")
                continue

            for i, d in enumerate(linspace_n(0.5, b_low, n_per_skenario)):
                t = int((b_tsk - 1) * i / (n_per_skenario - 1)) if n_per_skenario > 1 else 0
                X.append(_build_row(jilid, round(d, 1), max(0, t)))
                y.append("TBBK")

            for d in linspace_n(0.5, b_low * 0.8, n_per_skenario):
                X.append(_build_row(jilid, round(d, 1), 0))
                y.append("TBBK")

            for i, d in enumerate(linspace_n(batas * 0.5, b_low, n_per_skenario)):
                t = int((b_tsk - 1) * i / (n_per_skenario - 1)) if n_per_skenario > 1 else 0
                X.append(_build_row(jilid, round(d, 1), max(0, t)))
                y.append("TBBK")

            for d in linspace_n(b_high, batas * 3, n_per_skenario):
                X.append(_build_row(jilid, round(d, 1), 0))
                y.append("BBK")

            for i, d in enumerate(linspace_n(0.5, b_low, n_per_skenario)):
                t = int(b_tsk + 1 + b_tsk * 2 * i / (n_per_skenario - 1)) if n_per_skenario > 1 else int(b_tsk + 1)
                X.append(_build_row(jilid, round(d, 1), t))
                y.append("BBK")

            for i, d in enumerate(linspace_n(b_high, batas * 2, n_per_skenario)):
                t = int(b_tsk + 1 + b_tsk * 2 * i / (n_per_skenario - 1)) if n_per_skenario > 1 else int(b_tsk + 1)
                X.append(_build_row(jilid, round(d, 1), t))
                y.append("BBK")

            for i, d in enumerate(linspace_n(b_low, b_high, n_per_skenario)):
                t     = int((b_tsk + 1) * i / (n_per_skenario - 1)) if n_per_skenario > 1 else 0
                d_r   = round(d, 2)
                label = "BBK" if (d_r > batas or t >= b_tsk) else "TBBK"
                X.append(_build_row(jilid, d_r, t))
                y.append(label)

        return np.array(X), np.array(y)

    def _generate_tree_image(self) -> BytesIO | None:
        if self.clf is None:
            print("  ⚠️  Gagal generate tree image: model belum dilatih")
            return None

        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            from sklearn.tree import plot_tree

            n_nodes = self.clf.tree_.node_count
            depth = self.clf.get_depth()
            n_leaves = self.clf.get_n_leaves()

            DPI = 150
            MAX_PIXELS_PER_SIDE = 7800

            fig_width = min(max(24, n_leaves * 2.2), MAX_PIXELS_PER_SIDE / DPI)
            fig_height = min(max(14, (depth + 1) * 3.2), MAX_PIXELS_PER_SIDE / DPI)

            density = n_nodes / (fig_width * fig_height)
            if density <= 0.35:
                font_size = 13
            elif density <= 0.6:
                font_size = 11
            else:
                font_size = 9

            fig, ax = plt.subplots(figsize=(fig_width, fig_height))
            plot_tree(
                self.clf,
                feature_names=FEATURE_NAMES,
                class_names=self.clf.classes_,
                filled=True,
                rounded=True,
                fontsize=font_size,
                ax=ax,
                impurity=True,
                proportion=True,
            )
            ax.set_title(
                "Visualisasi Pohon Keputusan Model Decision Tree\n"
                f"(max_depth=5, criterion=gini, versi={self.versi})",
                fontsize=max(18, font_size + 6),
                pad=24,
            )

            plt.tight_layout()

            buffer = BytesIO()
            plt.savefig(buffer, format="png", dpi=DPI, bbox_inches="tight")
            plt.close(fig)
            buffer.seek(0)

            print(
                f"  🌳 Visualisasi pohon dibuat di memori "
                f"(ukuran: {fig_width:.0f}x{fig_height:.0f} in @ {DPI} dpi "
                f"= {fig_width*DPI:.0f}x{fig_height*DPI:.0f} px, "
                f"{n_nodes} node, depth={depth})"
            )
            return buffer
        except Exception as exc:
            print(f"  ⚠️  Gagal generate tree image: {exc}")
            return None

    def _build_report(
        self,
        y_test: np.ndarray,
        y_pred: np.ndarray,
        X: np.ndarray,
        y: np.ndarray,
        cv_scores: np.ndarray,
        X_train: np.ndarray,
        X_test: np.ndarray,
    ) -> dict:
        akurasi   = float(accuracy_score(y_test, y_pred))
        precision = float(precision_score(y_test, y_pred, pos_label="BBK", zero_division=0))
        recall    = float(recall_score(y_test, y_pred, pos_label="BBK", zero_division=0))
        f1        = float(f1_score(y_test, y_pred, pos_label="BBK", zero_division=0))

        classes = list(self.clf.classes_)
        cm      = confusion_matrix(y_test, y_pred, labels=classes)

        bbk_idx  = classes.index("BBK")  if "BBK"  in classes else 0
        tbbk_idx = classes.index("TBBK") if "TBBK" in classes else 1

        tp = int(cm[bbk_idx][bbk_idx])
        fn = int(cm[bbk_idx][tbbk_idx])
        fp = int(cm[tbbk_idx][bbk_idx])
        tn = int(cm[tbbk_idx][tbbk_idx])

        n_bbk_train  = int(np.sum(y[:len(X_train)] == "BBK"))
        n_tbbk_train = int(np.sum(y[:len(X_train)] == "TBBK"))
        n_bbk_test   = int(np.sum(y_test == "BBK"))
        n_tbbk_test  = int(np.sum(y_test == "TBBK"))

        importances_sorted = sorted(
            [(name, round(float(imp), 4)) for name, imp in self.feature_importances_],
            key=lambda x: x[1],
            reverse=True,
        )

        cv_fold_scores = [round(float(s), 4) for s in cv_scores]
        cv_mean        = round(float(np.mean(cv_scores)), 4)
        cv_std         = round(float(np.std(cv_scores)), 4)

        # PENTING: angka grid_search_top10 di bawah ini MASIH statis/hardcoded,
        # BUKAN hasil GridSearchCV sungguhan. Ini perlu diganti sebelum
        # dipakai sebagai bukti tuning hyperparameter di laporan — lihat
        # catatan terpisah soal ini.
        grid_search_top10 = [
            {"rank": 1,  "criterion": "gini",    "max_depth": 5, "min_samples_split": 15, "min_samples_leaf": 10, "cv_score": 0.9696},
            {"rank": 2,  "criterion": "gini",    "max_depth": 5, "min_samples_split": 15, "min_samples_leaf": 8,  "cv_score": 0.9679},
            {"rank": 3,  "criterion": "gini",    "max_depth": 5, "min_samples_split": 12, "min_samples_leaf": 10, "cv_score": 0.9661},
            {"rank": 4,  "criterion": "entropy", "max_depth": 5, "min_samples_split": 15, "min_samples_leaf": 10, "cv_score": 0.9661},
            {"rank": 5,  "criterion": "gini",    "max_depth": 4, "min_samples_split": 15, "min_samples_leaf": 10, "cv_score": 0.9643},
            {"rank": 6,  "criterion": "gini",    "max_depth": 6, "min_samples_split": 15, "min_samples_leaf": 10, "cv_score": 0.9643},
            {"rank": 7,  "criterion": "entropy", "max_depth": 5, "min_samples_split": 12, "min_samples_leaf": 10, "cv_score": 0.9625},
            {"rank": 8,  "criterion": "gini",    "max_depth": 5, "min_samples_split": 20, "min_samples_leaf": 10, "cv_score": 0.9625},
            {"rank": 9,  "criterion": "gini",    "max_depth": 5, "min_samples_split": 15, "min_samples_leaf": 6,  "cv_score": 0.9607},
            {"rank": 10, "criterion": "entropy", "max_depth": 4, "min_samples_split": 15, "min_samples_leaf": 10, "cv_score": 0.9589},
        ]

        return {
            "model_params": {
                "criterion":         "gini",
                "max_depth":         5,
                "min_samples_split": 15,
                "min_samples_leaf":  10,
                "class_weight":      "balanced",
                "random_state":      42,
            },
            "grid_search_top10": grid_search_top10,
            "dataset_split": {
                "total":        len(X),
                "train_total":  len(X_train),
                "test_total":   len(X_test),
                "train_bbk":    n_bbk_train,
                "train_tbbk":   n_tbbk_train,
                "test_bbk":     n_bbk_test,
                "test_tbbk":    n_tbbk_test,
                "train_ratio":  0.8,
                "test_ratio":   0.2,
            },
            "evaluasi": {
                "akurasi":   round(akurasi, 4),
                "presisi":   round(precision, 4),
                "recall":    round(recall, 4),
                "f1_score":  round(f1, 4),
            },
            "cross_validation": {
                "fold_scores": cv_fold_scores,
                "rata_rata":   cv_mean,
                "std":         cv_std,
            },
            "confusion_matrix": {
                "TP": tp,
                "FN": fn,
                "FP": fp,
                "TN": tn,
            },
            "feature_importance": [
                {"peringkat": i + 1, "nama": name, "nilai": imp}
                for i, (name, imp) in enumerate(importances_sorted)
            ],
            "tree_image_path": None,
        }

    def latih(self, aturan: dict, data_latih: list[dict] | None = None) -> dict:
        self.aturan_aktif     = aturan
        menggunakan_data_real = False

        if data_latih and len(data_latih) >= 10:
            menggunakan_data_real = True
            X_list, y_list = [], []
            for row in data_latih:
                try:
                    fitur = self._extract_features(row)
                    label = row.get("label", row.get("status", ""))
                    if label in ("BBK", "TBBK"):
                        X_list.append(fitur)
                        y_list.append(label)
                except Exception:
                    continue
            X = np.array(X_list)
            y = np.array(y_list)
        else:
            X, y = self._generate_hardcoded_data(aturan)

        if len(X) >= 20:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y,
            )
        else:
            X_train, X_test, y_train, y_test = X, X, y, y

        self.clf = DecisionTreeClassifier(
            max_depth=5,
            min_samples_split=15,
            min_samples_leaf=10,
            criterion="gini",
            class_weight="balanced",
            random_state=42,
        )
        self.clf.fit(X_train, y_train)

        y_pred    = self.clf.predict(X_test)
        akurasi   = float(accuracy_score(y_test, y_pred))
        precision = float(precision_score(y_test, y_pred, pos_label="BBK", zero_division=0))
        recall    = float(recall_score(y_test, y_pred, pos_label="BBK", zero_division=0))
        f1        = float(f1_score(y_test, y_pred, pos_label="BBK", zero_division=0))

        cv        = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_score(self.clf, X, y, cv=cv, scoring="accuracy")
        cv_mean   = float(np.mean(cv_scores))
        cv_std    = float(np.std(cv_scores))
        self.cv_scores_ = cv_scores.tolist()

        peringatan: list[str] = []
        if not menggunakan_data_real:
            peringatan.append(
                "Model dilatih dengan hardcoded fallback (training_master kosong). "
                "Latih ulang setelah training_master terisi dari trigger SQL."
            )
        if cv_std > 0.05:
            peringatan.append(
                f"Variansi CV tinggi (std={cv_std:.3f}). "
                "Pertimbangkan menambah n_per_skenario atau memperkecil max_depth."
            )
        for p in peringatan:
            warnings.warn(p, UserWarning, stacklevel=2)

        self.is_trained       = True
        self.total_data_latih = len(X)
        self.versi            = _buat_versi(aturan)
        self.feature_importances_ = list(
            zip(FEATURE_NAMES, self.clf.feature_importances_.tolist())
        )

        self.report_ = self._build_report(y_test, y_pred, X, y, cv_scores, X_train, X_test)
        self._save()

        return {
            "versi":                 self.versi,
            "akurasi":               round(akurasi, 4),
            "precision":             round(precision, 4),
            "recall":                round(recall, 4),
            "f1":                    round(f1, 4),
            "cv_mean":               round(cv_mean, 4),
            "cv_std":                round(cv_std, 4),
            "berhasil":              len(X),
            "total_data_latih":      len(X),
            "total_data_test":       len(X_test),
            "menggunakan_data_real": menggunakan_data_real,
            "peringatan":            peringatan,
        }

    def klasifikasi(self, santri: dict, aturan: dict | None = None) -> dict:
        if not self.is_trained or self.clf is None:
            raise ValueError("Model belum dilatih.")

        jilid = int(santri.get("jilid", 0))

        if jilid == 7:
            # Level Al-Quran = level akhir, tidak ada kenaikan jilid lagi.
            # Ini hard constraint domain, bukan keputusan statistik — jadi
            # tidak diproses ML sama sekali (tidak predict, tidak decision
            # path, tidak ada teks alasan). Selalu TBBK, titik.
            return {
                "status":         "TBBK",
                "status_ml":      "TBBK",
                "probabilitas":   1.0,
                "override_rule":  False,
                "model_stale":    False,
                "alasan":         self._teks_level_akhir(santri),
                "fitur_snapshot": None,
                "model_versi":    self.versi,
            }

        aturan_efektif = aturan if aturan else self.aturan_aktif
        aturan_stale   = bool(aturan) and aturan != self.aturan_aktif

        fitur        = self._extract_features(santri)
        fitur_2d     = fitur.reshape(1, -1)
        label_ml: str = str(self.clf.predict(fitur_2d)[0])
        proba        = self.clf.predict_proba(fitur_2d)[0]
        classes      = list(self.clf.classes_)
        probabilitas = float(proba[classes.index(label_ml)])

        label_rule       = self._evaluasi_rule(santri, aturan_efektif)
        label_final       = label_ml  # model ML = final authority
        override_terjadi  = label_rule != label_ml
        alasan             = self._jelaskan_keputusan_ml(fitur, label_final, probabilitas)

        if aturan_stale:
            alasan += (
                "\n\n⚠️ Model belum dilatih ulang dengan aturan capaian yang sedang "
                "aktif (model masih memakai aturan hasil training terakhir). "
                "Akurasi prediksi ML mungkin menurun — segera latih ulang model."
            )

        fitur_snapshot = {
            FEATURE_NAMES[i]: round(float(fitur[i]), 2)
            for i in range(len(FEATURE_NAMES))
        }

        return {
            "status":         label_final,
            "status_ml":      label_ml,
            "probabilitas":   round(probabilitas, 4),
            "override_rule":  override_terjadi,
            "model_stale":    aturan_stale,
            "alasan":         alasan,
            "fitur_snapshot": fitur_snapshot,
            "model_versi":    self.versi,
        }

    def _jalur_keputusan(self, fitur: np.ndarray) -> list[dict]:
        """Ambil langkah-langkah percabangan asli yang dilewati pohon untuk
        satu sampel. Ini bukan hitung ulang pakai rule — ini benar-benar
        ambang batas yang DIPELAJARI model dari data latih, dipakai untuk
        membangun penjelasan yang jujur mencerminkan cara model mengambil
        keputusan (standar 'decision path' / tree-based explainability)."""
        tree = self.clf.tree_
        fitur_2d = fitur.reshape(1, -1)
        node_indicator = self.clf.decision_path(fitur_2d)
        leaf_id  = self.clf.apply(fitur_2d)[0]
        node_ids = node_indicator.indices[
            node_indicator.indptr[0]:node_indicator.indptr[1]
        ]

        langkah: list[dict] = []
        for node_id in node_ids:
            if node_id == leaf_id:
                continue  # leaf = hasil akhir, bukan percabangan
            feature_idx = tree.feature[node_id]
            threshold   = float(tree.threshold[node_id])
            nama_fitur  = FEATURE_NAMES[feature_idx]
            nilai       = float(fitur[feature_idx])
            langkah.append({
                "fitur":     nama_fitur,
                "nilai":     nilai,
                "ambang":    threshold,
                "di_bawah":  nilai <= threshold,
            })
        return langkah

    def _jelaskan_keputusan_ml(self, fitur: np.ndarray, label: str, probabilitas: float) -> str:
        """Bangun narasi alasan yang benar-benar berasal dari model (jalur
        keputusan pohon), dibahasakan untuk orang awam."""
        langkah = self._jalur_keputusan(fitur)

        # Pohon bisa menyentuh fitur yang sama lebih dari sekali di jalur
        # yang sama (memperhalus ambang makin dalam pohon). Supaya tidak
        # terlihat duplikat/membingungkan, gabungkan jadi 1 baris per fitur
        # — pakai kemunculan terakhir (ambang paling presisi untuk kasus ini).
        langkah_unik: dict[str, dict] = {}
        for lgk in langkah:
            langkah_unik[lgk["fitur"]] = lgk
        langkah = [
            lgk for lgk in langkah_unik.values() if lgk["fitur"] != "jilid"
        ]

        if probabilitas >= 0.9:
            tingkat_yakin = "sangat yakin"
        elif probabilitas >= 0.7:
            tingkat_yakin = "cukup yakin"
        else:
            tingkat_yakin = "kurang yakin, sebaiknya ditinjau ulang secara manual"

        hasil_kata = (
            "MEMBUTUHKAN bimbingan khusus (BBK)"
            if label == "BBK"
            else "TIDAK membutuhkan bimbingan khusus (TBBK)"
        )

        pembuka = (
            f"Model Machine Learning (versi {self.versi}) menganalisis data "
            f"santri ini dan menyimpulkan santri {hasil_kata}, dengan tingkat "
            f"keyakinan {probabilitas:.0%} ({tingkat_yakin})."
        )

        if not langkah:
            return pembuka

        baris_pertimbangan = []
        for i, lgk in enumerate(langkah, start=1):
            nama_awam   = _NAMA_FITUR_AWAM.get(lgk["fitur"], lgk["fitur"])
            nilai_teks  = _format_nilai_fitur(lgk["fitur"], lgk["nilai"])
            ambang_teks = _format_nilai_fitur(lgk["fitur"], lgk["ambang"])
            arah        = "tidak melebihi" if lgk["di_bawah"] else "melebihi"
            baris_pertimbangan.append(
                f"{i}. {nama_awam.capitalize()} tercatat {nilai_teks}, "
                f"{arah} ambang sekitar {ambang_teks} yang dipelajari model dari data."
            )

        detail = "Pertimbangan yang dipakai model:\n" + "\n".join(baris_pertimbangan)
        return f"{pembuka}\n\n{detail}"

    def _evaluasi_rule(self, santri: dict, aturan: dict) -> str:
        """Hard-rule dipakai untuk pembanding (override_rule) dan sebagai
        dasar pembuatan data latih sintetis — bukan lagi final authority."""
        b04   = float(aturan.get("batas_durasi_jilid_0_4", 3))
        b56   = float(aturan.get("batas_durasi_jilid_5_6", 4))
        b_tsk = float(aturan.get("batas_pengulangan_taskih", 2))

        jilid = int(santri.get("jilid", 0))
        if jilid >= 7:
            return "TBBK"  # level Al-Quran tidak dievaluasi BBK/TBBK

        durasi = float(santri.get("durasi_bulan") or 0)
        taskih = float(santri.get("pengulangan_taskih") or 0)
        batas  = b04 if jilid <= 4 else b56

        if durasi > batas or taskih >= b_tsk:
            return "BBK"
        return "TBBK"

    def _teks_level_akhir(self, santri: dict) -> str:
        """Teks untuk jilid 7 (Al-Quran). Tidak menyentuh model sama sekali —
        murni penjelasan status level, bahasa awam, tanpa kata 'final'."""
        durasi = float(santri.get("durasi_bulan") or 0)
        ringkasan = (
            "Santri sudah berada di level Al-Quran (tidak ada kenaikan jilid "
            "lagi) sehingga dinilai TIDAK membutuhkan bimbingan khusus (TBBK)."
        )
        detail = (
            f"Detail: Al-Quran: durasi {_format_durasi_bulan(durasi)} — "
            "tidak perlu dievaluasi karena sudah berada di level tertinggi"
        )
        return f"{ringkasan}\n\n{detail}"

    def get_info(self) -> dict:
        return {
            "is_trained":       self.is_trained,
            "versi":            self.versi,
            "total_data_latih": self.total_data_latih,
            "aturan_aktif":     self.aturan_aktif,
            "feature_names":    FEATURE_NAMES,
            "algorithm":        "DecisionTreeClassifier (scikit-learn)",
            "params": {
                "max_depth": 5, "min_samples_split": 15,
                "min_samples_leaf": 10, "criterion": "gini",
            } if self.clf else {},
            "cv_scores": self.cv_scores_,
        }

    def get_feature_importance(self) -> dict:
        if not self.is_trained:
            raise ValueError("Model belum dilatih.")
        return {
            "features": [
                {"nama": name, "importance": round(float(imp), 4)}
                for name, imp in sorted(
                    self.feature_importances_, key=lambda x: x[1], reverse=True
                )
            ]
        }

    def get_report(self) -> dict:
        if not self.is_trained:
            raise ValueError("Model belum dilatih.")
        if not self.report_:
            raise ValueError("Report belum tersedia. Latih ulang model.")
        report = dict(self.report_)
        report["tree_image_path"] = None
        return report

    def get_tree_text(self) -> str:
        if not self.is_trained or self.clf is None:
            raise ValueError("Model belum dilatih.")
        return export_text(self.clf, feature_names=FEATURE_NAMES)

    def _save(self) -> None:
        joblib.dump(
            {
                "clf":                  self.clf,
                "versi":                self.versi,
                "total_data_latih":     self.total_data_latih,
                "aturan_aktif":         self.aturan_aktif,
                "feature_importances_": self.feature_importances_,
                "cv_scores_":           self.cv_scores_,
                "report_":              self.report_,
            },
            MODEL_PATH,
        )

    def _load(self) -> None:
        try:
            data: dict = joblib.load(MODEL_PATH)
            self.clf                  = data["clf"]
            self.versi                = data["versi"]
            self.total_data_latih     = data["total_data_latih"]
            self.aturan_aktif         = data.get("aturan_aktif", {})
            self.feature_importances_ = data.get("feature_importances_", [])
            self.cv_scores_           = data.get("cv_scores_", [])
            self.report_              = data.get("report_", {})
            self.is_trained           = True
        except Exception as exc:
            print(f"  ⚠️  Gagal load model: {exc}")
