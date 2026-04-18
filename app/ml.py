import os
import cv2
import numpy as np
import joblib
from sklearn.linear_model import LogisticRegression

# Directorio donde se guardarán los modelos
MODELS_DIR = "models"
MODEL_PATH = os.path.join(MODELS_DIR, "logistic_model.pkl")

# Crear el directorio si no existe (localmente o en Docker)
os.makedirs(MODELS_DIR, exist_ok=True)

def extract_color_histogram(image, bins=(8, 8, 8)):
    """
    Extrae el histograma de color 3D de una imagen y lo normaliza.
    Asume que la imagen ya está leída con OpenCV (formato BGR).
    """
    # Extraer el histograma usando las características de color BGR
    hist = cv2.calcHist([image], [0, 1, 2], None, bins,
                        [0, 256, 0, 256, 0, 256])
    
    # Normalizar el histograma
    cv2.normalize(hist, hist)
    
    # Aplanar el histograma a un array 1D
    return hist.flatten()

def train_model(X_data, y_labels):
    """
    Entrena un modelo de regresión logística usando características dadas y guarda el modelo.
    
    :param X_data: Lista de numpy arrays (histogramas de color).
    :param y_labels: Lista de strings con las etiquetas de cada imagen.
    """
    # Convertir a arreglos de numpy
    X = np.array(X_data)
    y = np.array(y_labels)
    
    # Inicializar el modelo de Regresión Logística
    # max_iter se aumenta para asegurar convergencia
    model = LogisticRegression(max_iter=1000, random_state=42)
    
    # Entrenar el modelo
    model.fit(X, y)
    
    # Guardar el modelo en disco (persistir)
    joblib.dump(model, MODEL_PATH)
    
    return {
        "status": "success",
        "message": f"Modelo entrenado exitosamente con {len(X)} muestras.",
        "classes": model.classes_.tolist()
    }

def predict_image(image):
    """
    Predice la clase de una nueva imagen utilizando el modelo persistido.
    """
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError("El modelo no ha sido entrenado. Por favor, entrena primero.")
        
    # Cargar el modelo
    model = joblib.load(MODEL_PATH)
    
    # Extraer características
    features = extract_color_histogram(image)
    
    # Predecir (se pasa una lista con 1 elemento porque predict espera un array 2D)
    prediction = model.predict([features])
    
    # Obtener la probabilidad de cada clase (opcional pero bueno para la respuesta API)
    probabilities = model.predict_proba([features])[0]
    class_probs = dict(zip(model.classes_, probabilities))
    
    return {
        "prediction": prediction[0],
        "probabilities": class_probs
    }
