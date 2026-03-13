import joblib
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.metrics import classification_report, confusion_matrix

# Configuración
INPUT_FILE = "bird_features.pkl"
MODEL_FILE = "bird_svm_model.pkl"
SCALER_FILE = "scaler.pkl"

def main():
    # 1. Cargar datos
    print("Cargando dataset...")
    data = joblib.load(INPUT_FILE)
    X = data['X']
    y = data['y']
    
    # 2. División en entrenamiento y prueba
    # Usamos stratify=y para asegurar que haya muestras de cada ave en ambos sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    
    print(f"Muestras de entrenamiento: {len(X_train)}")
    print(f"Muestras de prueba: {len(X_test)}")
    
    # 3. Escalado de características (Fundamental para SVM)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)
    
    # 4. Entrenamiento del SVM
    # Usamos C=1.0 y kernel='rbf' por defecto
    print("\nEntrenando modelo SVM...")
    model = SVC(kernel='rbf', C=10.0, gamma='scale', probability=True)
    model.fit(X_train_scaled, y_train)
    
    # 5. Evaluación
    y_pred = model.predict(X_test_scaled)
    
    print("\n--- Reporte de Clasificación ---")
    print(classification_report(y_test, y_pred))
    
    print("\n--- Matriz de Confusión ---")
    print(confusion_matrix(y_test, y_pred))
    
    # 6. Guardar el modelo y el escalador
    joblib.dump(model, MODEL_FILE)
    joblib.dump(scaler, SCALER_FILE)
    print(f"\n✓ Modelo guardado en: {MODEL_FILE}")
    print(f"✓ Escalador guardado en: {SCALER_FILE}")

if __name__ == "__main__":
    main()
