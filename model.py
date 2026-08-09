from __future__ import annotations

import os
import warnings
from collections import Counter
from io import BytesIO

import joblib
import numpy as np
from supabase import create_client, Client
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import (
    GridSearchCV,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.tree import DecisionTreeClassifier, export_text

FEATURE_NAMES: list[str] = [
    "jilid",
    "durasi_bulan",
    "pengulangan_taskih",
]

# Model disimpan langsung ke Supabase Storage lewat BytesIO — tidak pernah
# ditulis ke disk lokal. Ini menghindari ketergantungan pada folder /tmp
# yang tidak selalu ada/writable di semua environment (Vercel, Windows, dll).
SUPABASE_URL          = os.environ.get("SUPABASE_URL")
SUPABASE_SERVICE_KEY  = os.environ.get("SUPABASE_SERVICE_ROLE_KEY")
SUPABASE_BUCKET       = os.environ.get("SUPABASE_MODEL_BUCKET", "models")
SUPABASE_MODEL_KEY    = "model.joblib"

# Ruang pencarian hyperparameter untuk GridSearchCV. class_weight dan
# random_state sengaja tidak dimasukkan grid — keduanya kebutuhan domain
# (data timpang BBK/TBBK) dan reproducibility, bukan sesuatu yang perlu
# "dicari". n_jobs=1 di GridSearchCV (bukan -1) karena serverless Vercel
# cuma dapat 1 vCPU; paralelisme proses malah nambah overhead.
_PARAM_GRID: dict[str, list] = {
    "criterion":          ["gini", "entropy"],
    "max_depth":          [3, 4, 5, 6],
    "min_samples_split":  [10, 12, 15, 20],
    "min_samples_leaf":   [6, 8, 10],
}


def _get_supabase_client() -> Client | None:
    if not SUPABASE_URL or not SUPABASE_SERVICE_KEY:
        return None
    return create_client(SUPABASE_URL, SUPABASE_SERVICE_KEY)


def _pilih_n_splits(y: np.ndarray, target: int = 5) -> int:
    """StratifiedKFold butuh n_splits <= jumlah anggota kelas paling sedikit.
    Turunkan otomatis di bawah target kalau dataset (terutama data_latih
    real yang baru sedikit) belum cukup besar untuk 5-fold."""
    counts = Counter(y)
    if not counts:
        return 2
    return max(2, min(target, min(counts.values())))


def _top10_dari_grid(grid: GridSearchCV) -> list[dict]:
    """Ambil 10 kombinasi hyperparameter terbaik dari hasil GridSearchCV
    yang benar-benar dijalankan (cv_results_), bukan angka statis."""
    hasil = grid.cv_results_
    kombinasi = sorted(
        zip(hasil["params"], hasil["mean_test_score"]),
        key=lambda item: item[1],
        reverse=True,
    )[:10]
    return [
        {"rank": i + 1, "cv_score": round(float(score), 4), **params}
        for i, (params, score) in enumerate(kombinasi)
    ]


def _buat_versi(aturan: dict) -> str:
    b04   = int(aturan.get("batas_durasi_jilid_0_4", 3))
    b56   = int(aturan.get("batas_durasi_jilid_5_6", 4))
    b_tsk = int(aturan.get("batas_pengulangan_taskih", 2))
    return f"decision-tree_{b04}{b56}{b_tsk}"


def _format_durasi_bulan(durasi: float) -> str:
    """Konsisten dengan formatDurasiBulan di lib/format.ts (TypeScript)."""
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


_NAMA_FITUR_AWAM: dict[str, str] = {
    "jilid":               "level (jilid) santri",
    "durasi_bulan":        "lama belajar di level ini",
    "pengulangan_taskih":  "jumlah pengulangan taskih",
}


def _format_nilai_fitur(nama_fitur: str, nilai: float) -> str:
    if nama_fitur == "durasi_bulan":
        return _format_durasi_bulan(nilai)
    if nama_fitur == "jilid":
        j = int(round(nilai))
        return "Al-Quran" if j == 7 else f"Jilid {j}"
    if nama_fitur == "pengulangan_taskih":
        return f"{int(round(nilai))}x"
    return str(nilai)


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

        self._load()

    def _extract_features(self, santri: dict) -> np.ndarray:
        jilid  = int(santri.get("jilid", 0))
        durasi = float(santri.get("durasi_bulan") or 0)
        taskih = float(santri.get("pengulangan_taskih") or 0)
        return np.array([float(jilid), durasi, taskih], dtype=float)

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
                f"(versi={self.versi})",
                fontsize=max(18, font_size + 6),
                pad=24,
            )

            plt.tight_layout()

            buffer = BytesIO()
            plt.savefig(buffer, format="png", dpi=DPI, bbox_inches="tight")
            plt.close(fig)
            buffer.seek(0)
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
        grid_search_top10: list[dict],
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

        return {
            # Parameter aktual yang dipilih GridSearchCV untuk model ini,
            # bukan lagi nilai tetap — akan berubah mengikuti data latih.
            "model_params": {
                "criterion":         self.clf.criterion,
                "max_depth":         self.clf.max_depth,
                "min_samples_split": self.clf.min_samples_split,
                "min_samples_leaf":  self.clf.min_samples_leaf,
                "class_weight":      self.clf.class_weight,
                "random_state":      self.clf.random_state,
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
        self.aturan_aktif = aturan

        if not data_latih or len(data_latih) < 10:
            raise ValueError(
                "training_master kosong atau berisi kurang dari 10 baris. "
                "Tidak ada data sintetis yang di-generate otomatis — pastikan "
                "training_master sudah terisi (dari santri_progress) sebelum "
                "melatih model."
            )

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

        if len(X) >= 20:
            X_train, X_test, y_train, y_test = train_test_split(
                X, y, test_size=0.2, random_state=42, stratify=y,
            )
        else:
            X_train, X_test, y_train, y_test = X, X, y, y

        # GridSearchCV sungguhan: coba semua kombinasi di _PARAM_GRID,
        # pilih yang cv accuracy-nya tertinggi. n_splits diturunkan otomatis
        # kalau data_latih real yang dikirim masih sedikit.
        grid = GridSearchCV(
            estimator=DecisionTreeClassifier(class_weight="balanced", random_state=42),
            param_grid=_PARAM_GRID,
            cv=StratifiedKFold(n_splits=_pilih_n_splits(y_train), shuffle=True, random_state=42),
            scoring="accuracy",
            n_jobs=1,
        )
        grid.fit(X_train, y_train)
        self.clf = grid.best_estimator_

        y_pred    = self.clf.predict(X_test)
        akurasi   = float(accuracy_score(y_test, y_pred))
        precision = float(precision_score(y_test, y_pred, pos_label="BBK", zero_division=0))
        recall    = float(recall_score(y_test, y_pred, pos_label="BBK", zero_division=0))
        f1        = float(f1_score(y_test, y_pred, pos_label="BBK", zero_division=0))

        final_cv  = StratifiedKFold(n_splits=_pilih_n_splits(y), shuffle=True, random_state=42)
        cv_scores = cross_val_score(self.clf, X, y, cv=final_cv, scoring="accuracy")
        cv_mean   = float(np.mean(cv_scores))
        cv_std    = float(np.std(cv_scores))
        self.cv_scores_ = cv_scores.tolist()

        peringatan: list[str] = []
        if cv_std > 0.05:
            peringatan.append(
                f"Variansi CV tinggi (std={cv_std:.3f}). "
                "Pertimbangkan menambah jumlah data latih atau memperkecil max_depth."
            )
        for p in peringatan:
            warnings.warn(p, UserWarning, stacklevel=2)

        self.is_trained       = True
        self.total_data_latih = len(X)
        self.versi            = _buat_versi(aturan)
        self.feature_importances_ = list(
            zip(FEATURE_NAMES, self.clf.feature_importances_.tolist())
        )

        grid_search_top10 = _top10_dari_grid(grid)
        self.report_ = self._build_report(
            y_test, y_pred, X, y, cv_scores, X_train, X_test, grid_search_top10
        )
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
            "menggunakan_data_real": True,
            "best_params":           grid.best_params_,
            "peringatan":            peringatan,
        }

    def klasifikasi(self, santri: dict, aturan: dict | None = None) -> dict:
        if not self.is_trained or self.clf is None:
            raise ValueError("Model belum dilatih.")

        jilid = int(santri.get("jilid", 0))

        if jilid == 7:
            # Al-Quran = level akhir, hard constraint domain — tidak diproses ML.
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
        label_final      = label_ml  # model ML = final authority
        override_terjadi = label_rule != label_ml
        alasan           = self._jelaskan_keputusan_ml(fitur, label_final, probabilitas)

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
        """Ambang batas asli yang dipelajari model di sepanjang decision path
        untuk satu sampel — dasar untuk penjelasan yang jujur (bukan hitung
        ulang pakai rule)."""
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
                continue
            feature_idx = tree.feature[node_id]
            threshold   = float(tree.threshold[node_id])
            nilai       = float(fitur[feature_idx])
            langkah.append({
                "fitur":     FEATURE_NAMES[feature_idx],
                "nilai":     nilai,
                "ambang":    threshold,
                "di_bawah":  nilai <= threshold,
            })
        return langkah

    def _jelaskan_keputusan_ml(self, fitur: np.ndarray, label: str, probabilitas: float) -> str:
        langkah = self._jalur_keputusan(fitur)

        # Pohon bisa menyentuh fitur yang sama >1 kali di jalur yang sama;
        # ambil kemunculan terakhir (ambang paling presisi) agar tidak duplikat.
        langkah_unik: dict[str, dict] = {lgk["fitur"]: lgk for lgk in langkah}
        langkah = [lgk for lgk in langkah_unik.values() if lgk["fitur"] != "jilid"]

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
        """Dipakai untuk pembanding (override_rule) — bukan final authority
        untuk klasifikasi."""
        b04   = float(aturan.get("batas_durasi_jilid_0_4", 3))
        b56   = float(aturan.get("batas_durasi_jilid_5_6", 4))
        b_tsk = float(aturan.get("batas_pengulangan_taskih", 2))

        jilid = int(santri.get("jilid", 0))
        if jilid >= 7:
            return "TBBK"

        durasi = float(santri.get("durasi_bulan") or 0)
        taskih = float(santri.get("pengulangan_taskih") or 0)
        batas  = b04 if jilid <= 4 else b56

        if durasi > batas or taskih >= b_tsk:
            return "BBK"
        return "TBBK"

    def _teks_level_akhir(self, santri: dict) -> str:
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
            "algorithm":        "DecisionTreeClassifier (scikit-learn) + GridSearchCV",
            "params": {
                "max_depth":         self.clf.max_depth,
                "min_samples_split": self.clf.min_samples_split,
                "min_samples_leaf":  self.clf.min_samples_leaf,
                "criterion":         self.clf.criterion,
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
        """Serialisasi model ke memori lalu upload langsung ke Supabase
        Storage. Tidak menyentuh disk sama sekali — kalau kredensial
        Supabase belum ada, model tetap dipakai untuk sesi ini (di
        self.clf) tapi TIDAK persisten setelah proses berhenti."""
        client = _get_supabase_client()
        if client is None:
            print("  ⚠️  Supabase env var belum diset — model tidak dipersist.")
            return

        buffer = BytesIO()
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
            buffer,
        )
        buffer.seek(0)

        try:
            client.storage.from_(SUPABASE_BUCKET).upload(
                SUPABASE_MODEL_KEY,
                buffer.read(),
                file_options={"content-type": "application/octet-stream", "upsert": "true"},
            )
        except Exception as exc:
            print(f"  ⚠️  Gagal upload model ke Supabase Storage: {exc}")

    def _load(self) -> None:
        """Download model dari Supabase Storage langsung ke memori dan
        deserialisasi dari sana — tidak ada file perantara di disk."""
        client = _get_supabase_client()
        if client is None:
            return

        try:
            file_bytes = client.storage.from_(SUPABASE_BUCKET).download(SUPABASE_MODEL_KEY)
        except Exception as exc:
            print(f"  ⚠️  Model belum tersedia di Supabase Storage: {exc}")
            return

        try:
            data: dict = joblib.load(BytesIO(file_bytes))
            self.clf                  = data["clf"]
            self.versi                = data["versi"]
            self.total_data_latih     = data["total_data_latih"]
            self.aturan_aktif         = data.get("aturan_aktif", {})
            self.feature_importances_ = data.get("feature_importances_", [])
            self.cv_scores_           = data.get("cv_scores_", [])
            self.report_              = data.get("report_", {})
            self.is_trained           = True
        except Exception as exc:
            print(f"  ⚠️  Gagal load model dari bytes hasil download: {exc}")
