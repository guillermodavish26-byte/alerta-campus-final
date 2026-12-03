# Alerta Campus — proyecto final

Prototipo académico de orientación preventiva para la comunidad universitaria.

**Repositorio público:** https://github.com/guillermodavish26-byte/alerta-campus-final

Incluye interfaz Streamlit, API Flask, agente híbrido, clasificador NLP TF-IDF + Naive Bayes y clasificador visual ResNet50 opcional.

## Estado y resultados

- **NLP:** 162 frases curadas (121 entrenamiento, 41 prueba); accuracy 0.707, precision macro 0.757, recall macro 0.722 y F1 macro 0.706. No estima desempeño en situaciones reales.
- **Visión:** código de entrenamiento disponible en modelo_visual.py. No se incluyó BDD100K ni se entrenó/evaluó el modelo; la API informa que visión no está disponible y no produce predicciones inventadas.
- **Pruebas locales:** 12/12 pruebas funcionales pasaron. Diez frases de conversación se ejecutaron contra la API con el modelo textual cargado; detalles en evidencias/pruebas_integradas.txt.
- No se guardan intencionalmente textos ni imágenes; la carga de imágenes se elimina al terminar. Evita compartir datos personales.
- Ante peligro inmediato llama al **911**. La app no despacha ayuda, no conoce tu ubicación ni evalúa seguridad de rutas o personas.

## Ejecución local

Requiere Python 3.10 o superior. Desde esta carpeta, crea un entorno virtual, instala requirements.txt, copia secrets.toml.example como .streamlit/secrets.toml y ejecuta python api.py. En otra terminal ejecuta streamlit run app.py y abre http://localhost:8501. La API carga el modelo textual si está disponible. No subas .streamlit/secrets.toml.

## API REST

- GET /health: salud y estado de modelos.
- POST /api/v1/chat: JSON con el campo message.
- POST /api/v1/image: multipart image, JPG/PNG/WEBP hasta 8 MB; devuelve 503 mientras no exista modelo visual.
- GET /metrics: contadores y latencia agregados en memoria, sin texto de usuario.

Para exponer la API, configura API_TOKEN en Flask y el mismo valor en Streamlit Secrets. Usa HTTPS y conserva los secretos fuera del repositorio.

## Despliegue

El código ya está en el repositorio público. Streamlit Community Cloud alojará la interfaz; Flask requiere un host separado y Cloudflare Tunnel puede exponerlo. Los Quick Tunnels son temporales y dejan de funcionar cuando el proceso local se detiene.

**Estado actual:** no existe una URL pública de la aplicación. Streamlit Community Cloud requiere iniciar sesión y aceptar sus condiciones; Flask y Cloudflare Tunnel todavía no están activos. La prueba local sí se realizó. Sigue estos pasos después de completar el acceso a Streamlit:

1. Despliega app.py desde este repositorio en Community Cloud.
2. Ejecuta Flask en un equipo disponible con API_TOKEN configurado.
3. Crea un túnel Cloudflare a http://localhost:5000 y configura API_BASE_URL y API_TOKEN en Streamlit Secrets.
4. Verifica /health, chat, emergencia, validación de imágenes y errores desde el sitio público.

## Arquitectura

Usuario → Streamlit → API Flask → agente híbrido → regla 911, NLP y ResNet50 opcional → respuestas → interfaz.
