# API de Clasificación de Imágenes CIFAR-10 con FastAPI y Docker

Este proyecto despliega un modelo de CNN entrenado con TensorFlow/Keras para clasificar imágenes en 3 categorías: **Airplane**, **Automobile** y **Bird**.

## Estructura del Proyecto

```
UID/
├── train_and_save_model.py   # Script principal para entrenar y guardar el modelo
├── app.py                     # API FastAPI
├── Dockerfile                 # Configuración de Docker
├── requirements.txt           # Dependencias de Python
├── .dockerignore             # Archivos a ignorar en Docker
├── .gitignore             # Archivos a ignorar en Git
├── static/                    # Interfaz web
│   ├── index.html            # Página principal
│   ├── style.css             # Estilos CSS
│   └── script.js             # Lógica JavaScript
├── model/                     # Directorio con el modelo entrenado
│   ├── cifar10_model.h5      # Modelo guardado
│   └── class_names.npy       # Nombres de las clases
└── README.md                  # Este archivo
```

## Prerequisitos

- Python 3.10+ (con venv incluido)
- pip (gestor de paquetes de Python)
- Docker (para despliegue)

## Paso 0: Configurar el Ambiente Virtual

Es una buena práctica usar un ambiente virtual para aislar las dependencias del proyecto. Usaremos `venv` que viene incluido con Python (no necesitas instalar nada adicional).

### Crear el ambiente virtual

```bash
# Navega al directorio del proyecto
cd /ruta/a/UID

# Crear el ambiente virtual
python -m venv venv
```

### Activar el ambiente virtual

```bash
# En macOS/Linux:
source venv/bin/activate

# En Windows (CMD):
venv\Scripts\activate

# En Windows (PowerShell):
venv\Scripts\Activate.ps1
```

Una vez activado, verás `(venv)` al inicio de tu terminal. Esto indica que estás trabajando dentro del ambiente virtual.

### Desactivar el ambiente virtual

Cuando termines de trabajar, simplemente ejecuta:

```bash
deactivate
```

## Paso 1: Instalar Dependencias

Una vez que tengas el ambiente virtual activado, instala todas las dependencias del proyecto:

### Para Windows/Linux (mayoría de estudiantes)

```bash
# Asegúrate de tener el ambiente virtual activado
# Deberías ver (venv) en tu terminal

# Instalar todas las dependencias del proyecto
pip install -r requirements.txt
```

### Para Mac con Apple Silicon (M1/M2/M3/M4)

Si tienes una Mac con chip Apple Silicon, necesitas instalar TensorFlow de forma especial:

```bash
# Asegúrate de tener el ambiente virtual activado
# Deberías ver (venv) en tu terminal

# Primero instala las dependencias base
pip install fastapi==0.104.1 uvicorn[standard]==0.24.0 python-multipart==0.0.6 Pillow==10.1.0 numpy==1.26.2

# Luego instala TensorFlow para Mac (con soporte de GPU Metal)
pip install tensorflow-macos==2.15.0 tensorflow-metal
```

**Nota importante para Mac:** Si instalaste `tensorflow` (genérico) por error, desinstálalo primero:
```bash
pip uninstall tensorflow tensorflow-macos tensorflow-metal -y
pip install tensorflow-macos==2.15.0 tensorflow-metal
```

Este comando instalará:
- TensorFlow (para el modelo de ML)
- FastAPI (para la API)
- Uvicorn (servidor ASGI)
- Pillow (procesamiento de imágenes)
- NumPy (operaciones numéricas)
- Y otras dependencias necesarias

## Paso 2: Entrenar y Guardar el Modelo

Antes de desplegar la API, necesitas entrenar el modelo:

```bash
# Asegúrate de tener el ambiente virtual activado
# Deberías ver (venv) en tu terminal

# Entrenar y guardar el modelo
python train_and_save_model.py
```

Este script:
- Descarga el dataset CIFAR-10
- Filtra solo 3 clases (Airplane, Automobile, Bird)
- Entrena el modelo CNN
- Guarda el modelo en `model/cifar10_model.h5`
- Guarda los nombres de clases en `model/class_names.npy`

## Paso 3: Ejecutar la API

Una vez que tengas el modelo entrenado, puedes iniciar la API:

```bash
# Asegúrate de tener el ambiente virtual activado
# Deberías ver (venv) en tu terminal

# Iniciar el servidor
python app.py
```

O con uvicorn directamente:

```bash
uvicorn app:app --host 0.0.0.0 --port 8000 --reload
```

La API estará disponible en: http://localhost:8000

### Usar la Interfaz Web

Una vez que la API esté corriendo, abre tu navegador y ve a:

**http://localhost:8000**

Verás una interfaz web donde puedes:
- Arrastrar y soltar imágenes
- Hacer clic para seleccionar una imagen
- Ver la predicción con probabilidades visuales
- Probar con diferentes imágenes

![Interfaz Web del Clasificador]

La interfaz es responsive y fácil de usar para demostrar el modelo a tus estudiantes.

## Paso 4: Ejecutar con Docker

### Construir la imagen Docker

```bash
docker build -t cifar10-api .
```

### Ejecutar el contenedor

```bash
docker run -d -p 8000:8000 --name cifar10-classifier cifar10-api
```

### Ver logs del contenedor

```bash
docker logs -f cifar10-classifier
```

### Detener el contenedor

```bash
docker stop cifar10-classifier
docker rm cifar10-classifier
```

## Uso de la API

### Opción 1: Interfaz Web (Recomendada para demostración)

Abre tu navegador y ve a: **http://localhost:8000**

Usa la interfaz gráfica para cargar imágenes y ver las predicciones.

### Opción 2: Usar la API directamente (Para desarrolladores)

#### 1. Verificar que la API está corriendo

```bash
curl http://localhost:8000/health
```

Respuesta:
```json
{
  "status": "healthy",
  "model_loaded": true
}
```

#### 2. Ver las clases disponibles

```bash
curl http://localhost:8000/classes
```

Respuesta:
```json
{
  "classes": ["Airplane", "Automobile", "Bird"],
  "total": 3
}
```

#### 3. Clasificar una imagen con curl

```bash
curl -X POST "http://localhost:8000/predict" \
  -H "accept: application/json" \
  -H "Content-Type: multipart/form-data" \
  -F "file=@/ruta/a/tu/imagen.jpg"
```

Respuesta:
```json
{
  "success": true,
  "predicted_class": "Airplane",
  "confidence": 0.87,
  "probabilities": {
    "Airplane": 0.87,
    "Automobile": 0.08,
    "Bird": 0.05
  }
}
```

## Documentación Interactiva

Una vez que la API esté corriendo, puedes acceder a:

- **Swagger UI**: http://localhost:8000/docs
- **ReDoc**: http://localhost:8000/redoc

Desde Swagger UI puedes probar la API directamente en el navegador.

## Ejemplo con Python

```python
import requests

# URL de la API
url = "http://localhost:8000/predict"

# Abrir la imagen
with open("mi_imagen.jpg", "rb") as f:
    files = {"file": f}
    response = requests.post(url, files=files)

# Ver resultado
print(response.json())
```

## Ejemplo con JavaScript (fetch)

```javascript
const formData = new FormData();
formData.append('file', imageFile);

fetch('http://localhost:8000/predict', {
  method: 'POST',
  body: formData
})
  .then(response => response.json())
  .then(data => console.log(data))
  .catch(error => console.error('Error:', error));
```

## Notas para Estudiantes

### ¿Qué aprenderás con este proyecto?

1. **Entrenamiento de modelos**: Cómo entrenar y guardar un modelo de ML
2. **APIs REST**: Crear endpoints con FastAPI
3. **Procesamiento de imágenes**: Preprocesar imágenes para el modelo
4. **Contenerización**: Empaquetar aplicaciones con Docker
5. **Despliegue**: Hacer que el modelo sea accesible vía HTTP

### Posibles mejoras (ejercicios)

- Agregar validación de tamaño máximo de archivo
- Implementar rate limiting
- Agregar logging más detallado
- Crear un frontend simple con HTML/CSS/JS
- Agregar autenticación con JWT
- Implementar caché de predicciones
- Agregar métricas y monitoreo

## Troubleshooting

### El modelo no se carga
- Asegúrate de haber ejecutado `train_and_save_model.py` primero
- Verifica que exista el directorio `model/` con los archivos

### Error de memoria en Docker
- El modelo de TensorFlow puede usar mucha RAM
- Asigna más memoria a Docker (al menos 4GB recomendado)

### La imagen no se clasifica correctamente
- El modelo fue entrenado con imágenes de 32x32 píxeles
- Las imágenes deben ser de objetos similares a los del dataset CIFAR-10
- La precisión del modelo puede no ser perfecta

### Problemas con el ambiente virtual
- Si no puedes activar el ambiente virtual, verifica que lo hayas creado correctamente
- En Windows, puede que necesites ejecutar: `Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope CurrentUser`
- Asegúrate de estar en el directorio correcto del proyecto

### Error "ModuleNotFoundError: No module named 'tensorflow'"
- Verifica que el ambiente virtual esté activado (deberías ver `(venv)` en tu terminal)
- Instala las dependencias con: `pip install -r requirements.txt`
- Si tienes Mac con Apple Silicon, sigue las instrucciones específicas para Mac en el Paso 1

### Conflicto con Anaconda/Conda
Si tienes Anaconda instalado y ves `(base)` además de `(venv)` en tu terminal:

```bash
# 1. Desactiva conda primero
conda deactivate

# 2. Verifica que solo aparezca (venv)
# No deberías ver (base) en tu terminal

# 3. Verifica que estés usando el Python correcto
which python
# Debería mostrar: /ruta/a/tu/proyecto/venv/bin/python

# 4. Si conda se auto-activa cada vez, desactívalo
conda config --set auto_activate_base false

# 5. Cierra y abre una nueva terminal, luego activa solo venv
source venv/bin/activate  # macOS/Linux
```

### Error con TensorFlow en Mac
Si instalaste `tensorflow` en lugar de `tensorflow-macos`:
```bash
pip uninstall tensorflow tensorflow-macos tensorflow-metal -y
pip install tensorflow-macos==2.15.0 tensorflow-metal
```

## Recursos Adicionales

- [Documentación de FastAPI](https://fastapi.tiangolo.com/)
- [Documentación de TensorFlow](https://www.tensorflow.org/)
- [Documentación de Docker](https://docs.docker.com/)
- [Dataset CIFAR-10](https://www.cs.toronto.edu/~kriz/cifar.html)

## Licencia

Este proyecto es para uso educativo.
