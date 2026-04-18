FROM python:3.11-slim

# Establecer el directorio de trabajo
WORKDIR /code

# Se omite la instalación de dependencias gráficas y de rar (unrar) debido
# a problemas de red en el contenedor con los repositorios de Debian.

# Copiar el archivo de dependencias
COPY ./requirements.txt /code/requirements.txt

# Instalar las dependencias de Python sin usar caché para aligerar la imagen
RUN pip install --no-cache-dir -r /code/requirements.txt

# Copiar el código de la aplicación
COPY ./app /code/app

# Crear el directorio para los modelos
RUN mkdir -p /code/models

# Exponer el puerto
EXPOSE 8000

# Comando para iniciar la aplicación con Uvicorn
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
