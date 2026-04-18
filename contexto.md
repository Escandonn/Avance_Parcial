contexto:1. Descripción general del taller 
Este taller tiene como objetivo que los estudiantes construyan un agente de inteligencia artificial 
integrado con Telegram, orquestado mediante n8n (local o en la nube), que sea capaz de 
entrenar modelos de regresión logística para clasificación de imágenes basada en histogramas 
de color RGB. El servicio de Machine Learning se expone como API REST con FastAPI, y se 
hace accesible a través de un túnel con ngrok o Cloudflare. 
1.1 Objetivo de aprendizaje 
• Implementar un flujo de trabajo de ML end-to-end: desde la ingesta de datos hasta la 
predicción en producción. 
• Integrar un bot de Telegram como interfaz de usuario mediante n8n. 
• Orquestar herramientas (tools) de un agente de IA usando n8n con nodos de AI Agent. 
• Crear y consumir APIs REST con FastAPI y Uvicorn. 
• Exponer servicios locales a internet con ngrok o Cloudflare Tunnels. 
• Persistir modelos entrenados con pickle/joblib para reutilización. 
• Empaquetar todo el entorno con Docker y Docker Compose.                                                                      5.1 Dockerfile (API de ML) 
El Dockerfile debe partir de la imagen python:3.11-slim, instalar las dependencias del sistema 
necesarias para OpenCV (libgl1-mesa-glx, libglib2.0-0), copiar el requirements.txt e instalar las 
dependencias Python, copiar la carpeta app/ y crear el directorio models/. El comando de inicio 
debe ejecutar uvicorn apuntando a app.main:app en el host 0.0.0.0 y puerto 8000. Entrega 1: Levantar  API de ML con Docker 
• Desarrollar el API para entrenamiento y clasificación basado en el modelo desarrollado 
en clase. (Seleccionar un tema para la clasificación). 
1. Despliegue de servicio local. 
o Ejecutar: docker compose up --build -d 
o Verificar que la API responde: curl http://localhost:8000/health 
o Prueba de entrenamiento con el API local. 
o Prueba de clasificación con el API local. 
2. Crear el túnel 
o Ejecutar: ngrok http 8000 (o usar cloudflared tunnel --url http://localhost:8000) 
o Prueba de entrenamiento con el API pública. 
o Prueba de clasificación con el API pública.  enuque en este punto totoal modo tutorial