import os
import sys
import librosa
import numpy as np
import joblib

# Configuración
MODEL_FILE = "bird_svm_model.pkl"
SCALER_FILE = "scaler.pkl"
DURATION = 20
N_MFCC = 13

def extract_segments(file_path):
    """Extrae múltiples segmentos de 5 segundos de un archivo largo."""
    try:
        y_full, sr = librosa.load(file_path, sr=22050)
        samples_per_segment = DURATION * sr
        total_samples = len(y_full)
        
        segments = []
        for start in range(0, total_samples, samples_per_segment):
            end = start + samples_per_segment
            if end > total_samples: break # Ignoramos el resto final si es corto
            
            y = y_full[start:end]
            mfccs = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=N_MFCC)
            mfccs_mean = np.mean(mfccs.T, axis=0)
            spectral_centroids = librosa.feature.spectral_centroid(y=y, sr=sr)[0]
            centroid_mean = np.mean(spectral_centroids)
            
            segments.append(np.hstack([mfccs_mean, centroid_mean]))
        return segments
    except Exception as e:
        print(f"Error procesando audio: {e}")
        return []

def main():
    if len(sys.argv) < 2:
        print("Uso: python predict.py ruta/al/archivo.mp3")
        return

    file_path = sys.argv[1]
    if not os.path.exists(file_path):
        print(f"Error: El archivo {file_path} no existe.")
        return

    model = joblib.load(MODEL_FILE)
    scaler = joblib.load(SCALER_FILE)
    
    print(f"Analizando audio completo: {os.path.basename(file_path)}...")
    segments = extract_segments(file_path)
    
    if not segments:
        print("No se pudieron extraer segmentos válidos del audio.")
        return
        
    # Predecir cada segmento
    segments_scaled = scaler.transform(segments)
    all_probs = model.predict_proba(segments_scaled)
    
    # Promediar las probabilidades de todos los segmentos
    avg_probs = np.mean(all_probs, axis=0)
    class_idx = np.argmax(avg_probs)
    prediction = model.classes_[class_idx]
    confidence = avg_probs[class_idx] * 100
    
    print("\n" + "="*40)
    print(f"RESULTADO FINAL: {prediction}")
    print(f"CONFIANZA MEDIA: {confidence:.2f}%")
    print(f"SEGMENTOS ANALIZADOS: {len(segments)}")
    print("="*40)


if __name__ == "__main__":
    main()
