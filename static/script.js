const uploadArea = document.getElementById('uploadArea');
const fileInput = document.getElementById('fileInput');
const previewContainer = document.getElementById('previewContainer');
const imagePreview = document.getElementById('imagePreview');
const predictBtn = document.getElementById('predictBtn');
const loading = document.getElementById('loading');
const resultContainer = document.getElementById('resultContainer');
const error = document.getElementById('error');

let selectedFile = null;

// Click para seleccionar archivo
uploadArea.addEventListener('click', () => {
    fileInput.click();
});

// Drag and drop
uploadArea.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadArea.classList.add('dragover');
});

uploadArea.addEventListener('dragleave', () => {
    uploadArea.classList.remove('dragover');
});

uploadArea.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadArea.classList.remove('dragover');
    const files = e.dataTransfer.files;
    if (files.length > 0) {
        handleFile(files[0]);
    }
});

// Selección de archivo
fileInput.addEventListener('change', (e) => {
    if (e.target.files.length > 0) {
        handleFile(e.target.files[0]);
    }
});

function handleFile(file) {
    if (!file.type.startsWith('image/')) {
        showError('Por favor selecciona un archivo de imagen válido');
        return;
    }

    selectedFile = file;

    // Mostrar preview
    const reader = new FileReader();
    reader.onload = (e) => {
        imagePreview.src = e.target.result;
        previewContainer.style.display = 'block';
        resultContainer.style.display = 'none';
        error.style.display = 'none';
    };
    reader.readAsDataURL(file);
}

// Clasificar imagen
predictBtn.addEventListener('click', async () => {
    if (!selectedFile) return;

    // Ocultar resultado anterior
    resultContainer.style.display = 'none';
    error.style.display = 'none';
    loading.style.display = 'block';
    predictBtn.disabled = true;

    const formData = new FormData();
    formData.append('file', selectedFile);

    try {
        const response = await fetch('http://localhost:8000/predict', {
            method: 'POST',
            body: formData
        });

        const data = await response.json();

        if (data.success) {
            displayResults(data);
        } else {
            showError('Error al clasificar la imagen');
        }
    } catch (err) {
        showError('Error de conexión. Asegúrate de que la API esté corriendo en http://localhost:8000');
    } finally {
        loading.style.display = 'none';
        predictBtn.disabled = false;
    }
});

function displayResults(data) {
    // Mostrar clase predicha
    document.getElementById('prediction').textContent = data.predicted_class;

    // Mostrar confianza
    const confidencePercent = (data.confidence * 100).toFixed(2);
    document.getElementById('confidence').textContent = `Confianza: ${confidencePercent}%`;

    // Mostrar probabilidades
    const probabilitiesContainer = document.getElementById('probabilities');
    probabilitiesContainer.innerHTML = '<strong style="display: block; margin-bottom: 10px;">Probabilidades:</strong>';

    for (const [className, probability] of Object.entries(data.probabilities)) {
        const percent = (probability * 100).toFixed(2);
        const item = document.createElement('div');
        item.className = 'probability-item';
        item.innerHTML = `
            <span class="probability-label">${className}</span>
            <div class="probability-bar-container">
                <div class="probability-bar" style="width: ${percent}%"></div>
            </div>
            <span class="probability-value">${percent}%</span>
        `;
        probabilitiesContainer.appendChild(item);
    }

    resultContainer.style.display = 'block';
}

function showError(message) {
    error.textContent = message;
    error.style.display = 'block';
}
