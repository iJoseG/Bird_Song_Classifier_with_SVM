# 🐦 Clasificador de Cantos de Aves con SVM

Este proyecto utiliza técnicas de Procesamiento Digital de Señales (DSP) y Machine Learning para identificar especies de aves a partir de sus grabaciones de audio (.mp3). Utiliza la base de datos de **Xeno-Canto** para el entrenamiento y una **Máquina de Vector de Soporte (SVM)** como motor de clasificación.

## 🚀 Características principales
- **Descarga Automatizada**: Script de scraping para obtener muestras de Xeno-Canto sin necesidad de API Key.
- **Procesamiento de Audio**: Extracción de **MFCCs** (Mel-Frequency Cepstral Coefficients) y Centroide Espectral.
- **Segmentación Inteligente**: Divide audios largos en fragmentos de 5 segundos para maximizar el dataset y mejorar la precisión.
- **Predicción Robusta**: Analiza audios completos promediando las probabilidades de múltiples segmentos.
- **Visualización**: Generación de gráficas de fronteras de decisión mediante PCA (Proyección 2D).

## 🛠️ Tecnologías utilizadas
- **Python**
- **Librosa**: Análisis y procesamiento de audio.
- **Scikit-learn**: Implementación de SVM, PCA y escalado de datos.
- **Joblib**: Serialización del modelo y dataset.
- **Matplotlib/Seaborn**: Visualización de datos.

## 📁 Estructura del Proyecto
- `download_bird_songs.py`: Descarga 20 muestras por especie de Xeno-Canto.
- `feature_extraction.py`: Procesa los MP3 y extrae vectores numéricos (MFCC).
- `train_svm.py`: Entrena la SVM y genera el modelo `bird_svm_model.pkl`.
- `predict.py`: Script para clasificar archivos de audio nuevos.
- `visualize_svm.py`: Genera la gráfica de análisis de fronteras `svm_decision_boundaries.png`.
- `bird_sounds/`: Carpeta que contiene los audios organizados por especie.

## 📋 Instrucciones de Uso

### 1. Preparar el Entorno
Asegúrate de tener las librerías necesarias instaladas:
```bash
pip install librosa scikit-learn numpy joblib matplotlib seaborn tqdm
```

### 2. Adquisición de Datos
Ejecuta el script para descargar las muestras de las 5 especies predefinidas:
```bash
python download_bird_songs.py
```

### 3. Extracción y Entrenamiento
Procesa los audios para crear el dataset y entrena el modelo:
```bash
python feature_extraction.py
python train_svm.py
```
*Nota: El modelo actual alcanza una precisión aproximada del **99%** con las configuraciones actuales.*

### 4. Realizar Predicciones
Para identificar un ave en una grabación nueva:
```bash
python predict.py ruta/al/archivo_audio.mp3
```

### 5. Análisis Visual
Genera la gráfica de fronteras de decisión para ver cómo el modelo separa las especies:
```bash
python visualize_svm.py
```

## 📊 Especies Soportadas (Default)
El sistema está configurado inicialmente para:
1. **Mirlo** (*Turdus merula*)
2. **Gorrión** (*Passer domesticus*)
3. **Cuco** (*Cuculus canorus*)
4. **Ruiseñor** (*Luscinia megarhynchos*)
5. **Búho Real** (*Bubo bubo*)

---
Desarrollado para el análisis bioacústico con Machine Learning.
