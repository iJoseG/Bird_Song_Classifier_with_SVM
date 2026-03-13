import joblib
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import confusion_matrix

# Configuración
INPUT_FILE = "bird_features.pkl"

def plot_decision_boundaries(X, y, species_names):
    # 1. Reducción de dimensionalidad (PCA) para visualización en 2D
    # Como tenemos 14 características, no podemos graficarlas todas.
    # PCA encontrará las 2 direcciones de mayor varianza.
    pca = PCA(n_components=2)
    X_pca = pca.fit_transform(X)
    
    # Codificar etiquetas a números para el gráfico
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    # 2. Re-entrenar una SVM simple solo con los 2 componentes de PCA
    # Esto es solo para propósitos de visualización de fronteras
    svm_2d = SVC(kernel='rbf', C=10)
    svm_2d.fit(X_pca, y_encoded)
    
    # 3. Crear una malla (mesh) para dibujar las fronteras
    h = .02  # tamaño del paso en la malla
    x_min, x_max = X_pca[:, 0].min() - 1, X_pca[:, 0].max() + 1
    y_min, y_max = X_pca[:, 1].min() - 1, X_pca[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    
    # Predecir sobre la malla
    Z = svm_2d.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    # 4. Graficar
    plt.figure(figsize=(10, 8))
    plt.contourf(xx, yy, Z, cmap=plt.cm.coolwarm, alpha=0.3)
    
    # Graficar los puntos (muestras reales)
    scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=y_encoded, 
                         cmap=plt.cm.coolwarm, edgecolors='k')
    
    plt.title("Fronteras de Decisión SVM (Proyección PCA 2D)")
    plt.xlabel("Componente Principal 1")
    plt.ylabel("Componente Principal 2")
    
    # Leyenda
    plt.legend(handles=scatter.legend_elements()[0], labels=list(le.classes_))
    plt.savefig("svm_decision_boundaries.png")
    print("✓ Gráfica de fronteras guardada como: svm_decision_boundaries.png")

def plot_confusion_matrix(y_true, y_pred, labels):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=labels, yticklabels=labels)
    plt.title("Matriz de Confusión - Clasificación de Aves")
    plt.ylabel('Especie Real')
    plt.xlabel('Predicción del Modelo')
    plt.savefig("confusion_matrix.png")
    print("✓ Matriz de confusión guardada como: confusion_matrix.png")

def main():
    print("Cargando datos para visualización...")
    data = joblib.load(INPUT_FILE)
    X = data['X']
    y = data['y']
    
    # Normalización simple para PCA
    X_mean = np.mean(X, axis=0)
    X_std = np.std(X, axis=0)
    X_normalized = (X - X_mean) / X_std
    
    # Graficar fronteras
    plot_decision_boundaries(X_normalized, y, np.unique(y))
    
    print("\nVisualización completada.")

if __name__ == "__main__":
    main()
