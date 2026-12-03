"""Interfaz Streamlit para el agente Alerta Campus."""
from __future__ import annotations

import os
import requests
import streamlit as st

st.set_page_config(page_title="Alerta Campus", page_icon="🛡️", layout="centered")
def get_setting(name, default=""):
    try:
        return st.secrets.get(name, os.getenv(name, default))
    except FileNotFoundError:
        return os.getenv(name, default)

API = get_setting("API_BASE_URL", "http://127.0.0.1:5000").rstrip("/")
API_TOKEN = get_setting("API_TOKEN", "")
HEADERS = {"X-API-Token": API_TOKEN} if API_TOKEN else {}
TIMEOUT = 20

st.markdown("""
<style>
.block-container {max-width: 900px; padding-top: 1.8rem;}
.safety {padding: 1rem 1.2rem; border-left: 5px solid #b42318; background: #fff1f0;
border-radius: .35rem; color: #3d1714;}
.privacy {padding: .8rem 1rem; background: #eff8ff; border-radius: .35rem;}
</style>
""", unsafe_allow_html=True)

st.title("🛡️ Alerta Campus")
st.caption("Asistente educativo de orientación preventiva para la comunidad universitaria")
st.markdown('<div class="safety"><b>¿Hay peligro inmediato?</b> Llama al <b>911</b> ahora. '
            'Esta herramienta no despacha ayuda ni conoce tu ubicación.</div>', unsafe_allow_html=True)
st.write("")
st.markdown('<div class="privacy">No compartas nombres, teléfonos, ubicación exacta, contraseñas '
            'ni imágenes con rostros o datos identificables. Las conversaciones no se guardan '
            'intencionalmente; el servicio puede procesar el contenido durante la solicitud.</div>',
            unsafe_allow_html=True)

with st.sidebar:
    st.subheader("Acerca del asistente")
    st.write("Puede orientar sobre emergencias, extorsión, reportes, prevención, apoyo y privacidad.")
    st.write("El análisis visual solo intenta distinguir iluminación de día o noche. No determina si un lugar es seguro.")
    try:
        h = requests.get(f"{API}/health", timeout=5).json()
        st.success("API conectada")
        st.caption(f"Modelo textual: {'activo' if h.get('text_model') else 'modo reglas'}")
        st.caption(f"Modelo visual: {'activo' if h.get('visual_model') else 'no disponible'}")
    except requests.RequestException:
        st.error("API no disponible. Intenta más tarde.")
    st.caption("Prototipo académico. Verifica recomendaciones con canales institucionales.")

if "history" not in st.session_state:
    st.session_state.history = []
if "pending_visual" not in st.session_state:
    st.session_state.pending_visual = False
for item in st.session_state.history:
    with st.chat_message(item["role"]):
        st.markdown(item["content"])

prompt = st.chat_input("Escribe tu consulta sin incluir datos personales")
if prompt:
    st.session_state.history.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    with st.chat_message("assistant"):
        with st.spinner("Revisando tu consulta…"):
            try:
                response = requests.post(f"{API}/api/v1/chat", json={"message": prompt}, headers=HEADERS, timeout=TIMEOUT)
                data = response.json()
                if response.ok:
                    answer = data["reply"]
                    st.markdown(answer)
                    st.caption(f"Ruta: {data.get('route', 'n/a')} · Intención: {data.get('intent', 'n/a')}")
                    if data.get("intent") == "consulta_visual":
                        st.session_state.pending_visual = True
                    st.session_state.history.append({"role": "assistant", "content": answer})
                else:
                    answer = data.get("error", "No se pudo procesar la consulta.")
                    st.error(answer)
                    st.session_state.history.append({"role": "assistant", "content": answer})
            except requests.RequestException:
                answer = "No puedo conectar con el servicio. Ante peligro inmediato, llama al 911."
                st.error(answer)
                st.session_state.history.append({"role": "assistant", "content": answer})

if st.session_state.pending_visual:
    st.info("Adjunta una imagen solo si deseas conocer si parece de día o de noche. No se evalúa seguridad.")
    image_file = st.file_uploader("Imagen opcional (JPG, PNG o WEBP; máximo 8 MB)",
                                  type=["jpg", "jpeg", "png", "webp"], key="visual_upload")
    if image_file and st.button("Analizar iluminación"):
        try:
            image_response = requests.post(
                f"{API}/api/v1/image",
                files={"image": (image_file.name, image_file.getvalue(), image_file.type)},
                headers=HEADERS,
                timeout=60)
            payload = image_response.json()
            if image_response.ok:
                result = payload["result"]
                st.info(result.get("message", "Resultado visual disponible."))
                st.caption(f"Confianza del modelo: {result.get('confidence', 0):.1%}")
            else:
                st.warning(payload.get("error", "Análisis visual no disponible."))
        except requests.RequestException:
            st.error("No se pudo contactar el servicio visual. La imagen no se conserva en esta interfaz.")
        st.session_state.pending_visual = False

if st.button("Borrar conversación de esta sesión"):
    st.session_state.history = []
    st.session_state.pending_visual = False
    st.rerun()
