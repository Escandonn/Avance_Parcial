import io
import zipfile
import rarfile
import cv2
import numpy as np
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse
from .ml import extract_color_histogram, train_model, predict_image

app = FastAPI(
    title="API de Clasificación de Imágenes (Parcial IA)",
    description="API que entrena y clasifica imágenes usando Regresión Logística y características de Histogramas de Color RGB.",
    version="1.0.0"
)

@app.get("/health")
def health_check():
    """
    Endpoint para verificar el estado de la API.
    """
    return {"status": "ok", "message": "API de Machine Learning funcionando correctamente."}

@app.post("/train")
async def train_endpoint(file: UploadFile = File(...)):
    """
    Endpoint para entrenar el modelo.
    Recibe un archivo .zip o .rar que contiene carpetas nombradas según las clases, o imágenes sueltas.
    """
    is_zip = file.filename.endswith('.zip')
    is_rar = file.filename.endswith('.rar')
    
    if not (is_zip or is_rar):
        raise HTTPException(status_code=400, detail="El archivo debe ser un .zip o .rar")
        
    try:
        # Leer el archivo zip en memoria
        content = await file.read()
        
        if is_zip:
            archive = zipfile.ZipFile(io.BytesIO(content))
        else:
            archive = rarfile.RarFile(io.BytesIO(content))
        
        X_data = []
        y_labels = []
        
        # Iterar sobre los archivos dentro del ZIP o RAR
        for file_info in archive.infolist():
            # Normalizar separadores de ruta por si el ZIP/RAR fue creado en un entorno Windows no estándar
            filename = file_info.filename.replace('\\', '/')
            
            # Evitar carpetas u ocultos
            if file_info.is_dir() or filename.startswith('__MACOSX') or filename.split('/')[-1].startswith('.'):
                continue
                
            parts = filename.split('/')
            
            # Opción 1 (Clásica): Está en una carpeta -> la etiqueta es el nombre de la carpeta
            if len(parts) >= 2 and parts[-2]:
                label = parts[-2]
            # Opción 2: Está en la raíz del ZIP -> la etiqueta es el nombre de la imagen
            else:
                filename = parts[-1]
                # Extraemos solo las letras del principio del nombre (ej: "gato1.jpg" -> "gato", "manzana_2.png" -> "manzana")
                import re
                match = re.match(r"([a-zA-Z]+)", filename)
                if match:
                    label = match.group(1).lower()
                else:
                    label = "desconocido"
            
            # Leer la imagen
            with archive.open(file_info) as img_file:
                img_bytes = img_file.read()
                # Convertir bytes a formato legible por OpenCV
                nparr = np.frombuffer(img_bytes, np.uint8)
                image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                
                if image is not None:
                    # Extraer características usando la función en ml.py
                    features = extract_color_histogram(image)
                    X_data.append(features)
                    y_labels.append(label)
                    
        if len(X_data) == 0:
            raise HTTPException(status_code=400, detail="No se encontraron imágenes válidas en el archivo .zip")
            
        # Entrenar modelo
        result = train_model(X_data, y_labels)
        return JSONResponse(content=result)
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error durante el entrenamiento: {str(e)}")


@app.post("/predict")
async def predict_endpoint(file: UploadFile = File(...)):
    """
    Endpoint para predecir la clase de una imagen.
    Recibe una imagen (jpg, png, etc.)
    """
    # Validar que sea una imagen a nivel básico
    if not file.content_type.startswith("image/"):
        raise HTTPException(status_code=400, detail="El archivo debe ser una imagen.")
        
    try:
        # Leer bytes de la imagen
        contents = await file.read()
        nparr = np.frombuffer(contents, np.uint8)
        image = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        
        if image is None:
            raise HTTPException(status_code=400, detail="Error al procesar la imagen. Verifica que sea válida.")
            
        # Predecir
        result = predict_image(image)
        return JSONResponse(content=result)
        
    except FileNotFoundError as e:
        raise HTTPException(status_code=404, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error al predecir: {str(e)}")
