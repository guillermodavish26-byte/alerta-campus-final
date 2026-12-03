"""API REST Flask. No registra contenido de mensajes ni conserva archivos."""
from __future__ import annotations

import os
import hmac
import tempfile
import time
from pathlib import Path

from flask import Flask, jsonify, request

from agente import coordinar

BASE = Path(__file__).resolve().parent
MAX_UPLOAD = 8 * 1024 * 1024
app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_UPLOAD
app.config["JSON_SORT_KEYS"] = False

_text_model = None
_visual_model = None
_boot_error = None
_counts = {"requests": 0, "errors": 0, "latency_ms_total": 0}


def load_models():
    global _text_model, _visual_model, _boot_error
    try:
        import joblib
        model_path = BASE / "modelo_intenciones.joblib"
        if model_path.exists():
            _text_model = joblib.load(model_path)
        visual_path = BASE / "modelos" / "resnet50_iluminacion.keras"
        if visual_path.exists():
            import tensorflow as tf
            _visual_model = tf.keras.models.load_model(visual_path)
    except Exception as exc:  # evita filtrar detalles o texto de usuario
        _boot_error = type(exc).__name__


@app.before_request
def _start_timer():
    request.environ["_started_at"] = time.perf_counter()
    required = os.getenv("API_TOKEN", "")
    if request.path.startswith("/api/") and required:
        supplied = request.headers.get("X-API-Token", "")
        if not hmac.compare_digest(supplied, required):
            return jsonify({"error": "No autorizado."}), 401


@app.after_request
def _count_response(response):
    started = request.environ.get("_started_at")
    if started is not None:
        _counts["requests"] += 1
        _counts["latency_ms_total"] += int((time.perf_counter() - started) * 1000)
        if response.status_code >= 500:
            _counts["errors"] += 1
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Cache-Control"] = "no-store"
    return response


@app.get("/health")
def health():
    return jsonify({"status": "ok", "service": "alerta-campus-api",
                    "text_model": _text_model is not None,
                    "visual_model": _visual_model is not None,
                    "visual_note": "El clasificador visual puede estar deshabilitado."})


@app.post("/api/v1/chat")
def chat():
    body = request.get_json(silent=True)
    if not isinstance(body, dict) or not isinstance(body.get("message"), str):
        return jsonify({"error": "Se requiere JSON con campo message de texto."}), 400
    message = body["message"].strip()
    if not message or len(message) > 2000:
        return jsonify({"error": "El mensaje debe tener entre 1 y 2000 caracteres."}), 400
    try:
        result = coordinar(message, _text_model)
        return jsonify(result)
    except Exception:
        _counts["errors"] += 1
        app.logger.error("Fallo procesando una solicitud; contenido omitido")
        return jsonify({"error": "No se pudo procesar. Intenta de nuevo o llama al 911 ante peligro inmediato."}), 500


@app.post("/api/v1/image")
def image():
    upload = request.files.get("image")
    if upload is None or not upload.filename:
        return jsonify({"error": "Adjunta una imagen."}), 400
    if upload.mimetype not in {"image/jpeg", "image/png", "image/webp"}:
        return jsonify({"error": "Formatos permitidos: JPG, PNG o WEBP."}), 415
    if _visual_model is None:
        return jsonify({"error": "Clasificador visual no instalado; no se hizo predicción."}), 503
    suffix = {"image/jpeg": ".jpg", "image/png": ".png", "image/webp": ".webp"}[upload.mimetype]
    temp_name = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            temp_name = tmp.name
            size = 0
            while True:
                block = upload.stream.read(64 * 1024)
                if not block:
                    break
                size += len(block)
                if size > MAX_UPLOAD:
                    return jsonify({"error": "La imagen supera 8 MB."}), 413
                tmp.write(block)
        # Validación real del formato para no confiar solo en el MIME declarado.
        from PIL import Image
        with Image.open(temp_name) as im:
            im.verify()
        from modelo_visual import predecir_iluminacion
        result = predecir_iluminacion(_visual_model, temp_name)
        return jsonify({"result": result,
                        "notice": "Describe iluminación únicamente; no evalúa seguridad."})
    except Exception:
        _counts["errors"] += 1
        return jsonify({"error": "La imagen no pudo procesarse; no se conserva."}), 400
    finally:
        if temp_name and os.path.exists(temp_name):
            os.unlink(temp_name)


@app.get("/metrics")
def metrics():
    n = max(_counts["requests"], 1)
    return jsonify({"requests": _counts["requests"], "errors": _counts["errors"],
                    "mean_latency_ms": round(_counts["latency_ms_total"] / n, 2),
                    "text_model_loaded": _text_model is not None,
                    "visual_model_loaded": _visual_model is not None})


@app.errorhandler(413)
def too_large(_error):
    return jsonify({"error": "La solicitud supera el límite de 8 MB."}), 413


if __name__ == "__main__":
    load_models()
    app.run(host=os.getenv("HOST", "127.0.0.1"),
            port=int(os.getenv("PORT", "5000")), debug=False)
