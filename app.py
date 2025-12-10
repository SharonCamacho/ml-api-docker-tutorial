"""
API FastAPI para clasificación de imágenes CIFAR-10
Recibe una imagen y devuelve la predicción del modelo
"""

from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.responses import JSONResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from fastapi.middleware.cors import CORSMiddleware
from PIL import Image
import tensorflow as tf
import numpy as np
import io
import uvicorn

# Crear la aplicación FastAPI
app = FastAPI(
    title="CIFAR-10 Image Classifier",
    description="API para clasificar imágenes en 3 categorías: Airplane, Automobile, Bird",
    version="1.0.0"
)

# Configurar CORS para permitir peticiones desde el navegador
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Montar carpeta de archivos estáticos
app.mount("/static", StaticFiles(directory="static"), name="static")

# Cargar el modelo al iniciar la aplicación
MODEL_PATH = "model/cifar10_model.h5"
CLASS_NAMES_PATH = "model/class_names.npy"

try:
    model = tf.keras.models.load_model(MODEL_PATH)
    class_names = np.load(CLASS_NAMES_PATH)
    print("✓ Modelo cargado exitosamente")
except Exception as e:
    print(f"Error cargando el modelo: {e}")
    model = None
    class_names = ['Airplane', 'Automobile', 'Bird']


def preprocess_image(image: Image.Image) -> np.ndarray:
    """
    Preprocesa la imagen para el modelo
    - Convierte a RGB
    - Redimensiona a 32x32
    - Normaliza los valores entre 0 y 1
    """
    # Convertir a RGB si es necesario
    if image.mode != 'RGB':
        image = image.convert('RGB')

    # Redimensionar a 32x32 (tamaño esperado por el modelo)
    image = image.resize((32, 32))

    # Convertir a array de numpy
    img_array = np.array(image)

    # Normalizar (0-255 -> 0-1)
    img_array = img_array / 255.0

    # Agregar dimensión de batch
    img_array = np.expand_dims(img_array, axis=0)

    return img_array


@app.get("/")
async def root():
    """Sirve la interfaz web"""
    return FileResponse("static/index.html")


@app.get("/health")
async def health():
    """Verifica el estado del servicio"""
    return {
        "status": "healthy" if model is not None else "unhealthy",
        "model_loaded": model is not None
    }


@app.get("/classes")
async def get_classes():
    """Devuelve las clases que el modelo puede predecir"""
    return {
        "classes": class_names.tolist(),
        "total": len(class_names)
    }


@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    """
    Predice la clase de una imagen enviada

    Args:
        file: Archivo de imagen (JPG, PNG, etc.)

    Returns:
        JSON con la predicción, probabilidades y clase predicha
    """
    # Verificar que el modelo esté cargado
    if model is None:
        raise HTTPException(
            status_code=500,
            detail="Modelo no disponible. Por favor entrena y guarda el modelo primero."
        )

    # Verificar tipo de archivo
    if not file.content_type.startswith('image/'):
        raise HTTPException(
            status_code=400,
            detail="El archivo debe ser una imagen"
        )

    try:
        # Leer la imagen
        contents = await file.read()
        image = Image.open(io.BytesIO(contents))

        # Preprocesar
        processed_image = preprocess_image(image)

        # Hacer predicción
        predictions = model.predict(processed_image, verbose=0)
        predicted_class_idx = np.argmax(predictions[0])
        predicted_class = class_names[predicted_class_idx]
        confidence = float(predictions[0][predicted_class_idx])

        # Crear respuesta con todas las probabilidades
        probabilities = {
            class_names[i]: float(predictions[0][i])
            for i in range(len(class_names))
        }

        return JSONResponse(content={
            "success": True,
            "predicted_class": predicted_class,
            "confidence": confidence,
            "probabilities": probabilities
        })

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=f"Error procesando la imagen: {str(e)}"
        )


if __name__ == "__main__":
    # Ejecutar el servidor
    uvicorn.run(
        "app:app",
        host="0.0.0.0",
        port=8000,
        reload=True
    )
