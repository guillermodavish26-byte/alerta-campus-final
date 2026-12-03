"""Integración de texto e imagen para el prototipo Alerta Campus."""
from pathlib import Path
import joblib
import tensorflow as tf
from modelo_visual import predecir_iluminacion
from chatbot_seguridad import clasificar as clasificar_reglas, INTENCIONES

ROOT = Path(__file__).resolve().parent

def cargar_modelos(ruta_texto=ROOT / "modelo_intenciones.joblib",
                   ruta_visual=ROOT / "salidas_visual" / "resnet50_iluminacion.keras"):
    texto = joblib.load(ruta_texto)
    visual = tf.keras.models.load_model(ruta_visual)
    return texto, visual

def atender(texto_usuario, modelo_textual, modelo_visual=None, image_path=None):
    """Predice intención y, solo si hay imagen, agrega un descriptor de luz.

    En todos los casos se recalca que la salida visual no representa un juicio
    sobre seguridad, riesgo personal ni recomendación de ruta.
    """
    regla = clasificar_reglas(texto_usuario)
    intencion = modelo_textual.predict([texto_usuario])[0]
    # La regla de emergencia del Avance 1 se conserva como resguardo prioritario.
    if regla == "emergencia" or intencion == "emergencia":
        return {"intencion": intencion,
                "respuesta": "Si hay riesgo inmediato, llama al 911. Este sistema no puede despachar ayuda."}
    if intencion == "consulta_visual":
        if image_path is None:
            return {"intencion": intencion,
                    "respuesta": "Adjunta una imagen para estimar si la iluminación se parece a día o noche. No determina si el lugar es seguro."}
        if modelo_visual is None:
            return {"intencion": intencion,
                    "respuesta": "El clasificador visual aún no está cargado. No puedo interpretar la imagen."}
        resultado = predecir_iluminacion(modelo_visual, image_path)
        return {"intencion": intencion, **resultado}
    respuesta = INTENCIONES.get(intencion, {}).get(
        "respuesta", "No entendí. Prueba: emergencia, extorsión, reporte, prevención, apoyo, privacidad o despedida.")
    return {"intencion": intencion, "respuesta": respuesta}
