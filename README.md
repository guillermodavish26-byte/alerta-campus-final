# Alerta Campus — proyecto final

Prototipo académico de orientación preventiva para la comunidad universitaria.

- **Código:** https://github.com/guillermodavish26-byte/alerta-campus-final
- **Aplicación:** https://alerta-campus-final.streamlit.app/
- **API de demostración:** https://nights-salvation-align-charges.trycloudflare.com/health

La app de Streamlit Community Cloud se conecta a una API Flask local mediante un Cloudflare Quick Tunnel. El endpoint /health permite comprobar la conexión. La URL del túnel es temporal: deja de responder si se apagan Flask, cloudflared o el equipo anfitrión; un reinicio puede generar otra URL. No es un servicio de producción.

## Componentes y resultados

- **NLP:** TF-IDF + Naive Bayes; corpus curado de 162 frases (121 entrenamiento, 41 prueba). Accuracy 0.707, precision macro 0.757, recall macro 0.722, F1 macro 0.706. No estima desempeño en incidentes reales.
- **Agente híbrido:** prioriza regla 911, clasifica intenciones y se abstiene ante baja confianza.
- **Visión:** existe código de entrenamiento con ResNet50, pero no se cuenta con datos BDD100K ni pesos entrenados; la función visual permanece no disponible y no genera predicciones.
- **Pruebas:** 12/12 pruebas funcionales automatizadas pasaron. Desde la app pública se verificaron una consulta de emergencia y una de apoyo; la API pública /health contestó y el endpoint protegido rechaza solicitudes sin clave.

Ante peligro inmediato, llama al 911. Este prototipo no contacta emergencias ni conoce tu ubicación. No compartas nombres, direcciones, teléfonos, contraseñas ni imágenes identificables.

## Arquitectura

Usuario → Streamlit → API Flask → agente híbrido → regla 911 / NLP / visión opcional → respuestas seguras → interfaz.

## Ejecución local

Python 3.10 o superior. Instala requirements.txt, configura .streamlit/secrets.toml desde secrets.toml.example y ejecuta python api.py más streamlit run app.py. No publiques el archivo de secretos.

La interfaz consume API_BASE_URL y API_TOKEN desde Secrets. Flask recibe el mismo token en su entorno. El despliegue de demostración utiliza Python 3.12. Para una dirección estable se necesita alojar Flask en un servicio administrado o configurar un túnel nombrado con dominio propio.

## Evidencias

Consulta evidencias/pruebas_integradas.txt, metricas_texto.json y tests/. GitHub Actions ejecuta la suite al actualizar el repositorio.
