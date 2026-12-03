"""Agente híbrido coordinador para Alerta Campus.

Política: detección reactiva de emergencia > clasificación deliberativa de
intención > posible análisis visual opt-in. Nunca emite una calificación de
seguridad ni almacena conversaciones o imágenes.
"""
from __future__ import annotations

from chatbot_seguridad import clasificar as clasificar_reglas, INTENCIONES

EMERGENCIA_MSG = (
    "Si existe peligro inmediato, llama al 911 ahora y sigue las instrucciones "
    "del operador. Alerta Campus no contacta servicios de emergencia ni conoce tu ubicación."
)


def coordinar(texto: str, clasificador_texto=None, clasificador_visual=None,
              ruta_imagen=None, umbral: float = 0.35) -> dict:
    """Coordina los módulos y devuelve respuesta, confianza y motivo de decisión."""
    regla = clasificar_reglas(texto or "")
    if regla == "emergencia":
        return {"intent": "emergencia", "reply": EMERGENCIA_MSG,
                "confidence": 1.0, "route": "emergency_override",
                "visual": None}

    intent, confidence = "desconocido", 0.0
    if clasificador_texto is not None and (texto or "").strip():
        try:
            intent = str(clasificador_texto.predict([texto])[0])
            if hasattr(clasificador_texto, "predict_proba"):
                confidence = float(max(clasificador_texto.predict_proba([texto])[0]))
        except Exception:
            intent = "desconocido"

    if intent == "emergencia":
        return {"intent": "emergencia", "reply": EMERGENCIA_MSG,
                "confidence": confidence, "route": "text_emergency_override",
                "visual": None}

    if confidence < umbral:
        intent = "desconocido"

    visual = None
    if intent == "consulta_visual":
        if not ruta_imagen:
            reply = "Si quieres, adjunta una imagen para describir solo su iluminación (día/noche). No evalúa seguridad."
        elif clasificador_visual is None:
            reply = "El análisis de imagen no está disponible en esta instalación."
        else:
            try:
                from modelo_visual import predecir_iluminacion
                visual = predecir_iluminacion(clasificador_visual, ruta_imagen)
                reply = visual.get("message", "Análisis visual completado con limitaciones.")
            except Exception:
                reply = "No pude procesar la imagen. Intenta con otra imagen sin datos personales."
        return {"intent": intent, "reply": reply, "confidence": confidence,
                "route": "visual_opt_in", "visual": visual}

    if intent == "desconocido":
        reply = "No identifiqué la consulta. Puedes preguntar por emergencia, extorsión, reportes, prevención, apoyo o privacidad."
    else:
        reply = INTENCIONES.get(intent, {}).get("respuesta", "Puedo intentar orientarte si reformulas la pregunta.")
    return {"intent": intent, "reply": reply, "confidence": confidence,
            "route": "text_classifier" if intent != "desconocido" else "fallback",
            "visual": visual}
