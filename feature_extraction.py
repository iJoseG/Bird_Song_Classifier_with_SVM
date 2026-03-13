import os
import librosa
import numpy as np
import joblib
from tqdm import tqdm

# Configuración
DATA_DIR = "bird_sounds"
OUTPUT_FILE = "bird_features.pkl"
DURATION = 5  # Segundos a analizar por archivo
N_MFCC = 13   # Número de coeficientes MFCC a extraer

def extract_features_segmented(file_path):
    """Carga un audio y lo divide en múltiples segmentos de 5 segundos."""
    try:
        # Cargar el audio completo
        y_full, sr = librosa.load(file_path, sr=22050)
        
        # Calcular cuántas muestras hay en 5 segundos
        samples_per_segment = DURATION * sr
        total_samples = len(y_full)
        
        segment_features = []
        
        # Recorrer el audio en saltos de 5 segundos
        for start in range(0, total_samples, samples_per_segment):
            end = start + samples_per_segment
            
            # Si el último segmento es muy corto (< 3 seg), lo ignoramos
            if end > total_samples:
                if (total_samples - start) < (3 * sr):
                    break
                y = y_full[start:]
            else:
                y = y_full[start:end]

            # Extraer características para este segmento
            mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
            mfccs_mean = np.mean(mfccs.T, axis=0)
            
            spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
            centroid_mean = np.mean(spectral_centroids)
            
            feature_vector = np.hstack([mfccs_mean, centroid_mean])
            segment_features.append(feature_vector)
        
        return segment_features
        
    except Exception as e:
        print(f"Error procesando {file_path}: {e}")
        return []


def main():
    features = []
    labels = []
    
    # Obtener lista de especies (subcarpetas)
    species_folders = [d for d in os.listdir(DATA_DIR) if os.path.isdir(os.path.join(DATA_DIR, d))]
    
    print(f"Iniciando extracción de características para {len(species_folders)} especies...")
    
    for species in species_folders:
        species_path = os.path.join(DATA_DIR, species)
        print(f"\nProcesando categoría: {species}")
        
        files = [f for f in os.listdir(species_path) if f.endswith('.mp3')]
        
        for file in tqdm(files):
            file_path = os.path.join(species_path, file)
            feats_list = extract_features_segmented(file_path)
            
            for f in feats_list:
                features.append(f)
                labels.append(species)
    
    # Convertir a arrays de numpy
    X = np.array(features)
    y = np.array(labels)
    
    print(f"\nExtracción completada:")
    print(f"- Total de muestras: {len(X)}")
    print(f"- Dimensiones del vector de características: {X.shape[1]}")
    
    # Guardar el dataset procesado
    dataset = {'X': X, 'y': y}
    joblib.dump(dataset, OUTPUT_FILE)
    print(f"✓ Dataset guardado en: {OUTPUT_FILE}")

if __name__ == "__main__":
    if not os.path.exists(DATA_DIR):
        print(f"Error: La carpeta {DATA_DIR} no existe. Ejecuta primero el script de descarga.")
    else:
        main()
