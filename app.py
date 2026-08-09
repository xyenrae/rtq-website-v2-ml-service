from __future__ import annotations

from dotenv import load_dotenv

load_dotenv()

from flask import Flask, jsonify, request, send_file
from flask_cors import CORS

from model import DecisionTreeModel

app = Flask(__name__)
CORS(app)

# Cache in-memory per aturan_id. Di Vercel (serverless) cache ini bisa
# hilang tiap cold start — tidak masalah, karena get_model() otomatis
# _load() ulang dari Supabase Storage pakai aturan_id yang diminta.
_models: dict[str, DecisionTreeModel] = {}


def get_model(aturan_id: str) -> DecisionTreeModel:
    if aturan_id not in _models:
        m = DecisionTreeModel()
        m._load(aturan_id)  # boleh gagal (belum pernah dilatih) — is_trained tetap False
        _models[aturan_id] = m
    return _models[aturan_id]


def _extract_aturan_id(body: dict, aturan: dict | None) -> str | None:
    if aturan and aturan.get("id"):
        return aturan["id"]
    return body.get("aturan_id")


@app.get("/health")
def health():
    return jsonify({
        "status": "ok",
        "models_cached": list(_models.keys()),
    })


@app.post("/klasifikasi")
def klasifikasi():
    body: dict = request.get_json(force=True) or {}
    aturan: dict | None = body.pop("aturan", None)

    aturan_id = _extract_aturan_id(body, aturan)
    if not aturan_id:
        return jsonify({"error": "aturan.id (atau aturan_id) wajib dikirim"}), 400

    model = get_model(aturan_id)
    if not model.is_trained:
        return jsonify({"error": f"Model untuk aturan_id={aturan_id} belum pernah dilatih."}), 400

    try:
        return jsonify(model.klasifikasi(body, aturan=aturan))
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400
    except Exception as exc:
        return jsonify({"error": f"Internal error: {exc}"}), 500


@app.post("/klasifikasi/batch")
def klasifikasi_batch():
    body: dict        = request.get_json(force=True) or {}
    santri_list: list = body.get("santri_list", [])
    aturan: dict | None = body.get("aturan")

    if not isinstance(santri_list, list):
        return jsonify({"error": "santri_list harus berupa array"}), 400

    aturan_id = _extract_aturan_id(body, aturan)
    if not aturan_id:
        return jsonify({"error": "aturan.id (atau aturan_id) wajib dikirim"}), 400

    model = get_model(aturan_id)
    if not model.is_trained:
        return jsonify({"error": f"Model untuk aturan_id={aturan_id} belum pernah dilatih."}), 400

    hasil: list[dict] = []
    berhasil = 0
    gagal    = 0

    for santri in santri_list:
        santri_id = santri.get("id", "")
        try:
            res = model.klasifikasi(santri, aturan=aturan)
            hasil.append({"id": santri_id, "success": True, **res})
            berhasil += 1
        except Exception as exc:
            hasil.append({"id": santri_id, "success": False, "error": str(exc)})
            gagal += 1

    return jsonify({"hasil": hasil, "berhasil": berhasil, "gagal": gagal})


@app.post("/latih")
def latih():
    body: dict      = request.get_json(force=True) or {}
    aturan: dict    = body.get("aturan", {})
    data_latih: list | None = body.get("data_latih")

    if not aturan:
        return jsonify({"error": "Field 'aturan' wajib diisi"}), 400

    required_keys = ["batas_durasi_jilid_0_4", "batas_durasi_jilid_5_6", "batas_pengulangan_taskih"]
    for key in required_keys:
        if key not in aturan:
            return jsonify({"error": f"Field aturan.{key} wajib diisi"}), 400

    aturan_id = aturan.get("id") or body.get("aturan_id")
    if not aturan_id:
        return jsonify({"error": "aturan.id (atau aturan_id) wajib diisi"}), 400

    try:
        model = DecisionTreeModel()
        hasil = model.latih(aturan, data_latih=data_latih, aturan_id=aturan_id)
        _models[aturan_id] = model  # update cache supaya request berikutnya langsung dapat versi baru
        return jsonify(hasil)
    except Exception as exc:
        return jsonify({"error": f"Gagal melatih model: {exc}"}), 500


@app.get("/model/info")
def model_info():
    aturan_id = request.args.get("aturan_id")
    if not aturan_id:
        return jsonify({"error": "query param aturan_id wajib diisi"}), 400
    return jsonify(get_model(aturan_id).get_info())


@app.get("/model/feature-importance")
def feature_importance():
    aturan_id = request.args.get("aturan_id")
    if not aturan_id:
        return jsonify({"error": "query param aturan_id wajib diisi"}), 400
    try:
        return jsonify(get_model(aturan_id).get_feature_importance())
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@app.get("/model/report")
def model_report():
    aturan_id = request.args.get("aturan_id")
    if not aturan_id:
        return jsonify({"error": "query param aturan_id wajib diisi"}), 400
    try:
        return jsonify(get_model(aturan_id).get_report())
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


@app.get("/model/tree-image")
def tree_image():
    aturan_id = request.args.get("aturan_id")
    if not aturan_id:
        return jsonify({"error": "query param aturan_id wajib diisi"}), 400

    model = get_model(aturan_id)
    if not model.is_trained:
        return jsonify({"error": "Model belum dilatih."}), 404

    buffer = model._generate_tree_image()
    if buffer is None:
        return jsonify({"error": "Gagal membuat visualisasi pohon."}), 500

    return send_file(
        buffer,
        mimetype="image/png",
        as_attachment=False,
        download_name="tree_visualization.png",
    )


@app.get("/model/tree-text")
def tree_text():
    aturan_id = request.args.get("aturan_id")
    if not aturan_id:
        return jsonify({"error": "query param aturan_id wajib diisi"}), 400
    try:
        return jsonify({"tree_text": get_model(aturan_id).get_tree_text()})
    except ValueError as exc:
        return jsonify({"error": str(exc)}), 400


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
