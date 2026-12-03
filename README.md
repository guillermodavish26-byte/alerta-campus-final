# Alerta Campus — proyecto final

Prototipo académico de orientación preventiva para comunidad universitaria. Incluye Streamlit, API Flask, agente híbrido, clasificador NLP TF-IDF + Naive Bayes, y un componente ResNet50 opcional.

## Estado verificado y límites

- NLP: evaluación holdout guardada en `metricas_texto.json` (162 ejemplos; 41 en prueba); accuracy 0.707, precision macro 0.757, recall macro 0.722, F1 macro 0.706. Corpus curado pequeño; no es una estimación de uso real.
- ResNet50: código y flujo de entrenamiento en `modelo_visual.py`; no se entregó BDD100K ni pesos ni evaluación ejecutada. La API debe informar “no disponible” y no inventar predicciones hasta que se instale un modelo y se evalúe.
- Pruebas locales reproducibles: `python -m unittest discover -s tests -v`.
- No se almacenan intencionalmente textos ni imágenes. Métricas agregadas en memoria; subidas temporales se borran. Evitar datos personales.
- Ante peligro inmediato: llama al 911. La app no despacha ayuda, no conoce ubicación y no determina seguridad de rutas o personas.

## Ejecución local

Python 3.10 o superior recomendado. Desde este directorio:

```bash
python -m venv .venv
source .venv/bin/activate       # Windows: .venv\\Scripts\\activate
pip install -r requirements.txt
cp secrets.toml.example .streamlit/secrets.toml
python api.py
```

En otra terminal:

```bash
streamlit run app.py
```

Abrir `http://localhost:8501`. La API inicia con reglas si el paquete `modelo_intenciones.joblib` no puede cargarse. No subas `.streamlit/secrets.toml`.

## Endpoints

- `GET /health`: disponibilidad de servicios.
- `POST /api/v1/chat`: JSON `{"message":"..."}`; devuelve intención, respuesta, ruta y confianza orientativa.
- `POST /api/v1/image`: multipart `image`, JPG/PNG/WEBP, límite 8 MB. Responde 503 cuando el clasificador visual no está instalado.
- `GET /metrics`: contadores y latencia agregados en memoria, sin contenido de usuario.

Configura `API_TOKEN` en el proceso Flask y el mismo valor en Secrets de Streamlit cuando expongas la API. El token se envía en `X-API-Token`. Usa HTTPS y rota secretos.

## Despliegue con recursos del proyecto

Streamlit Community Cloud despliega la interfaz desde un repositorio GitHub y no hospeda automáticamente el proceso Flask de este ejemplo. La API debe ejecutarse separadamente, por ejemplo en un equipo administrado, y exponerse mediante Cloudflare Tunnel. Los Quick Tunnels son temporales: al reiniciar la sesión cambia la URL y la app deja de responder. Configura Streamlit Secrets con `API_BASE_URL` y `API_TOKEN`; no guardes secretos en el repositorio. Publica solo después de revisar acceso, límites, avisos y consentimiento.

1. Crea un repositorio público con estos archivos y sube el código.
2. En `share.streamlit.io`, conecta GitHub, elige `app.py` y despliega.
3. Ejecuta la API en el host protegido con `API_TOKEN`.
4. Crea un túnel Cloudflare a `http://localhost:5000`; copia su URL HTTPS a Secrets.
5. Comprueba `/health`, una consulta de emergencia (debe responder 911), una consulta normal, errores 400/415/503, y revisa la página desde una ventana privada.

No hay URL pública publicada en esta entrega: no existe en este entorno sesión autenticada para GitHub, Streamlit Cloud o Cloudflare, ni un servidor persistente autorizado para mantener el túnel. No se debe presentar una URL inventada como despliegue funcional.

## Arquitectura

```mermaid
flowchart LR
 U[Usuario] --> W[Interfaz Streamlit]
 W -->|HTTPS + token| API[API Flask]
 API --> A[Agente híbrido]
 A --> R[Regla de emergencia 911]
 A --> N[NLP TF-IDF + Naive Bayes]
 A --> V[ResNet50 opcional: iluminación]
 N --> K[Respuestas seguras / conocimiento]
 V --> K
 K --> API --> W --> U
```

## Evidencia de verificación

El 3 de diciembre de 2026 se ejecutó localmente la suite: 12/12 pruebas pasaron. Se probaron diez frases contra el modelo textual cargado en la API: las nueve intenciones previstas fueron clasificadas y una consulta ambigua activó la abstención. El detalle y las métricas están en `evidencias/pruebas_integradas.txt`. La interfaz local también se revisó en navegador. No hubo prueba en nube y el clasificador visual sigue deshabilitado.
