from flask import Flask, render_template, request, jsonify, send_from_directory
from werkzeug.utils import secure_filename
import os
import traceback

from config import OUTPUT_DIR
from predictor_core import predictor

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024 * 1024  # 64 MB

_loaded = False
_load_error = None


def ensure_loaded():
    global _loaded, _load_error
    if _loaded:
        return True, None
    try:
        predictor.load_all()
        _loaded = True
        _load_error = None
        return True, None
    except Exception as e:
        _load_error = str(e)
        return False, _load_error


@app.route("/")
def index():
    ok, err = ensure_loaded()
    return render_template(
        "index.html",
        loaded=ok,
        load_error=err,
        xgb_weight=predictor.xgb_weight,
        lgb_weight=predictor.lgb_weight,
        threshold=predictor.threshold,
        device=predictor.device,
    )


@app.route("/api/predict_text", methods=["POST"])
def predict_text():
    ok, err = ensure_loaded()
    if not ok:
        return jsonify({"ok": False, "error": err}), 500

    data = request.get_json(force=True)
    smiles = data.get("smiles", "")
    protein = data.get("protein", "")

    try:
        result = predictor.predict_one(smiles, protein)
        return jsonify({"ok": True, "result": result})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e), "trace": traceback.format_exc()}), 400


@app.route("/api/predict_csv", methods=["POST"])
def predict_csv():
    ok, err = ensure_loaded()
    if not ok:
        return jsonify({"ok": False, "error": err}), 500

    if "file" not in request.files:
        return jsonify({"ok": False, "error": "No file uploaded."}), 400

    file = request.files["file"]
    if file.filename == "":
        return jsonify({"ok": False, "error": "Empty filename."}), 400
    if not file.filename.lower().endswith(".csv"):
        return jsonify({"ok": False, "error": "Only CSV files are supported."}), 400

    os.makedirs(OUTPUT_DIR, exist_ok=True)
    upload_name = secure_filename(file.filename)
    upload_path = os.path.join(OUTPUT_DIR, "upload_" + upload_name)
    file.save(upload_path)

    try:
        result = predictor.predict_csv(upload_path)
        return jsonify({"ok": True, "result": result})
    except Exception as e:
        return jsonify({"ok": False, "error": str(e), "trace": traceback.format_exc()}), 400


@app.route("/download/<path:filename>")
def download(filename):
    return send_from_directory(OUTPUT_DIR, filename, as_attachment=True)


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
