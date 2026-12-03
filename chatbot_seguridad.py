"""Prototipo educativo basado en reglas y tokenización NLTK.

Uso: python chatbot_seguridad.py
Requiere Python >=3.10 y nltk. No reemplaza servicios oficiales.
"""
from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

import nltk
from nltk.tokenize import wordpunct_tokenize


INTENCIONES = {
    "emergencia": {
        "disparadores": {"emergencia", "peligro", "auxilio", "ayuda", "herido", "incendio", "arma", "amenaza", "ahora"},
        "respuesta": "Si hay riesgo inmediato para una persona, llama al 911 ahora. Aléjate a un lugar seguro y sigue las instrucciones del operador. Este bot no puede despachar ayuda.",
    },
    "extorsion": {
        "disparadores": {"extorsion", "extorsión", "llamada", "amenaza", "deposito", "depósito", "dinero", "secuestro"},
        "respuesta": "No deposites ni compartas códigos o datos. Cuelga, conserva el número y mensajes, y verifica por otro medio con tu familia. Si está ocurriendo una emergencia o hay riesgo inmediato, llama al 911; para orientación/denuncia de delitos, consulta el 088 o 089 según el caso.",
    },
    "reporte": {
        "disparadores": {"reportar", "reporte", "denunciar", "denuncia", "anonima", "anónima", "sospechoso", "drogas"},
        "respuesta": "Para una emergencia en curso marca 911. Para denuncia anónima de hechos que no requieren respuesta inmediata, la SSPC identifica el 089; confirma el canal y procedimiento vigente en fuentes oficiales.",
    },
    "prevencion": {
        "disparadores": {"caminar", "ruta", "noche", "segura", "seguro", "prevencion", "prevención", "transporte", "cajero", "autobus", "autobús"},
        "respuesta": "Como medidas generales: comparte tu plan con alguien de confianza, usa zonas iluminadas y concurridas, mantén el teléfono disponible y evita publicar tu ubicación en tiempo real. No puedo evaluar rutas ni seguridad en vivo.",
    },
    "apoyo": {
        "disparadores": {"apoyo", "orientacion", "orientación", "campus", "universidad", "tutor", "acompanar", "acompañar", "psicologico", "psicológico"},
        "respuesta": "Contacta al área de bienestar, seguridad o tutoría de tu campus por sus canales institucionales. Si hay riesgo inmediato, usa 911. El prototipo no conoce directorios locales ni gestiona citas.",
    },
    "privacidad": {
        "disparadores": {"datos", "privacidad", "guardar", "ubicacion", "ubicación", "nombre", "informacion", "información"},
        "respuesta": "Este prototipo local no guarda conversaciones. No escribas aquí nombres, direcciones, teléfonos, contraseñas ni otros datos sensibles.",
    },
    "saludo": {
        "disparadores": {"hola", "buenas", "inicio", "hey"},
        "respuesta": "Hola. Soy Alerta Campus, un prototipo de orientación preventiva. Puedo ayudar con emergencias, extorsión, reportes, prevención, apoyo universitario y privacidad. ¿Qué necesitas?",
    },
    "despedida": {
        "disparadores": {"adios", "adiós", "gracias", "terminar", "salir", "bye"},
        "respuesta": "Gracias por usar Alerta Campus. Si aparece un riesgo inmediato, llama al 911.",
    },
}


def normalizar(texto: str) -> list[str]:
    """Minúsculas, elimina diacríticos y tokeniza con NLTK sin modelos externos."""
    texto = unicodedata.normalize("NFKD", texto.lower())
    texto = "".join(c for c in texto if not unicodedata.combining(c))
    return [t for t in wordpunct_tokenize(texto) if re.search(r"\w", t)]


def clasificar(texto: str) -> str:
    tokens = set(normalizar(texto))
    # Riesgo inmediato tiene prioridad sobre categorías generales.
    if tokens & {"emergencia", "peligro", "auxilio", "herido", "incendio", "arma"}:
        return "emergencia"
    puntuaciones = {k: len(tokens & v["disparadores"]) for k, v in INTENCIONES.items()}
    max_score = max(puntuaciones.values(), default=0)
    if max_score == 0:
        return "desconocido"
    # Orden fijo para resultados reproducibles en empates.
    prioridad = ["extorsion", "reporte", "prevencion", "apoyo", "privacidad", "saludo", "despedida"]
    return next(k for k in prioridad if puntuaciones[k] == max_score)


def responder(texto: str) -> tuple[str, str]:
    intencion = clasificar(texto)
    respuesta = INTENCIONES.get(intencion, {}).get(
        "respuesta", "No entendí. Prueba: emergencia, extorsión, reporte, prevención, apoyo universitario o privacidad."
    )
    return intencion, respuesta


def main() -> None:
    print("Alerta Campus | escribe 'salir' para terminar")
    while True:
        entrada = input("Tú: ").strip()
        intent, answer = responder(entrada)
        print(f"Bot [{intent}]: {answer}")
        if intent == "despedida":
            break


if __name__ == "__main__":
    main()
