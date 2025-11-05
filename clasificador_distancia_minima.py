import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.metrics import accuracy_score, confusion_matrix, classification_report
from sklearn.preprocessing import LabelEncoder, StandardScaler
import matplotlib.pyplot as plt
import seaborn as sns

# Cargar los datos
df = pd.read_csv('train.csv')

# Exploración inicial
print("Dimensiones del dataset:", df.shape)
print("\nPrimeras filas:")
print(df.head())
print("\nInformación del dataset:")
print(df.info())

# Preprocesamiento
# Eliminar columnas no numéricas para el clasificador de distancia
columnas_numericas = ['Age', 'Flight Distance', 'Inflight wifi service', 
                     'Departure/Arrival time convenient', 'Ease of Online booking',
                     'Gate location', 'Food and drink', 'Online boarding', 
                     'Seat comfort', 'Inflight entertainment', 'On-board service',
                     'Leg room service', 'Baggage handling', 'Checkin service',
                     'Inflight service', 'Cleanliness', 'Departure Delay in Minutes',
                     'Arrival Delay in Minutes']

# Verificar valores nulos
print("\nValores nulos por columna:")
print(df[columnas_numericas].isnull().sum())

# Eliminar filas con valores nulos
df_clean = df[columnas_numericas + ['satisfaction']].dropna()

# Codificar la variable objetivo
le = LabelEncoder()
df_clean['satisfaction_encoded'] = le.fit_transform(df_clean['satisfaction'])

print(f"\nClases originales: {le.classes_}")
print(f"Clases codificadas: {df_clean['satisfaction_encoded'].unique()}")

# Preparar datos
X = df_clean[columnas_numericas]
y = df_clean['satisfaction_encoded']

# Normalizar los datos (importante para clasificadores basados en distancia)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# Implementación del clasificador de Distancia Mínima (Nearest Centroid)
class MinimumDistanceClassifier:
    def __init__(self):
        self.centroids = None
        self.classes = None

    def get_params(self, deep=True):
        return {}

    def set_params(self, **params):
        return self

    def fit(self, X, y):
        self.classes = np.unique(y)
        self.centroids = []
        for cls in self.classes:
            class_samples = X[y == cls]
            centroid = np.mean(class_samples, axis=0)
            self.centroids.append(centroid)
        self.centroids = np.array(self.centroids)
        return self

    def predict(self, X):
        predictions = []
        for sample in X:
            distances = [np.linalg.norm(sample - centroid) for centroid in self.centroids]
            predicted_class = self.classes[np.argmin(distances)]
            predictions.append(predicted_class)
        return np.array(predictions)

    def score(self, X, y):
        predictions = self.predict(X)
        return accuracy_score(y, predictions)

# 1. VALIDACIÓN HOLD-OUT 70/30
print("=" * 60)
print("1. VALIDACIÓN HOLD-OUT 70/30")
print("=" * 60)

X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42, stratify=y)

# Entrenar el clasificador
clf_holdout = MinimumDistanceClassifier()
clf_holdout.fit(X_train, y_train)

# Predecir en el conjunto de prueba
y_pred_holdout = clf_holdout.predict(X_test)

# Calcular accuracy
accuracy_holdout = accuracy_score(y_test, y_pred_holdout)
print(f"Accuracy (Hold-Out): {accuracy_holdout:.4f}")

# Matriz de confusión
cm_holdout = confusion_matrix(y_test, y_pred_holdout)
print("\nMatriz de Confusión (Hold-Out):")
print(cm_holdout)

# Reporte de clasificación
print("\nReporte de Clasificación (Hold-Out):")
print(classification_report(y_test, y_pred_holdout, target_names=le.classes_))

# 2. VALIDACIÓN 10-FOLD CROSS-VALIDATION
print("\n" + "=" * 60)
print("2. VALIDACIÓN 10-FOLD CROSS-VALIDATION")
print("=" * 60)

# Configurar k-fold cross-validation
kfold = KFold(n_splits=10, shuffle=True, random_state=42)
clf_cv = MinimumDistanceClassifier()

# Realizar cross-validation
cv_scores = cross_val_score(clf_cv, X_scaled, y, cv=kfold, scoring='accuracy')

print("Accuracy por fold:")
for i, score in enumerate(cv_scores, 1):
    print(f"Fold {i}: {score:.4f}")

print(f"\nAccuracy promedio (10-Fold CV): {cv_scores.mean():.4f} (+/- {cv_scores.std() * 2:.4f})")

# Entrenar con todos los datos para obtener matriz de confusión final
clf_final = MinimumDistanceClassifier()
clf_final.fit(X_scaled, y)
y_pred_cv = clf_final.predict(X_scaled)

# Matriz de confusión para todos los datos
cm_cv = confusion_matrix(y, y_pred_cv)
print("\nMatriz de Confusión (Todos los datos):")
print(cm_cv)

# VISUALIZACIONES
print("\n" + "=" * 60)
print("VISUALIZACIONES")
print("=" * 60)

# Crear subplots
fig, axes = plt.subplots(2, 2, figsize=(15, 12))

# 1. Matriz de confusión Hold-Out
sns.heatmap(cm_holdout, annot=True, fmt='d', cmap='Blues', 
           xticklabels=le.classes_, yticklabels=le.classes_, ax=axes[0, 0])
axes[0, 0].set_title('Matriz de Confusión - Hold-Out 70/30')
axes[0, 0].set_xlabel('Predicción')
axes[0, 0].set_ylabel('Real')

# 2. Matriz de confusión Cross-Validation
sns.heatmap(cm_cv, annot=True, fmt='d', cmap='Blues', 
           xticklabels=le.classes_, yticklabels=le.classes_, ax=axes[0, 1])
axes[0, 1].set_title('Matriz de Confusión - Todos los datos')
axes[0, 1].set_xlabel('Predicción')
axes[0, 1].set_ylabel('Real')

# 3. Comparación de accuracy
methods = ['Hold-Out 70/30', '10-Fold CV']
accuracies = [accuracy_holdout, cv_scores.mean()]
colors = ['skyblue', 'lightcoral']

bars = axes[1, 0].bar(methods, accuracies, color=colors, alpha=0.7)
axes[1, 0].set_title('Comparación de Accuracy')
axes[1, 0].set_ylabel('Accuracy')
axes[1, 0].set_ylim(0, 1)

# Añadir valores en las barras
for bar, accuracy in zip(bars, accuracies):
    height = bar.get_height()
    axes[1, 0].text(bar.get_x() + bar.get_width()/2., height + 0.01,
                   f'{accuracy:.4f}', ha='center', va='bottom')

# 4. Scores de Cross-Validation
axes[1, 1].plot(range(1, 11), cv_scores, marker='o', linestyle='-', color='green')
axes[1, 1].set_title('Accuracy por Fold (10-Fold CV)')
axes[1, 1].set_xlabel('Fold')
axes[1, 1].set_ylabel('Accuracy')
axes[1, 1].set_xticks(range(1, 11))
axes[1, 1].grid(True, alpha=0.3)

# Añadir línea del promedio
mean_accuracy = cv_scores.mean()
axes[1, 1].axhline(y=mean_accuracy, color='red', linestyle='--', 
                  label=f'Promedio: {mean_accuracy:.4f}')
axes[1, 1].legend()

plt.tight_layout()
plt.show()

# RESULTADOS FINALES
print("\n" + "=" * 60)
print("RESULTADOS FINALES")
print("=" * 60)
print(f"Accuracy Hold-Out 70/30: {accuracy_holdout:.4f}")
print(f"Accuracy 10-Fold CV: {cv_scores.mean():.4f}")

# Análisis adicional de la matriz de confusión
print("\nANÁLISIS DE LA MATRIZ DE CONFUSIÓN (Hold-Out):")
tn, fp, fn, tp = cm_holdout.ravel()
print(f"Verdaderos Negativos: {tn}")
print(f"Falsos Positivos: {fp}")
print(f"Falsos Negativos: {fn}")
print(f"Verdaderos Positivos: {tp}")

# Métricas adicionales
precision = tp / (tp + fp) if (tp + fp) > 0 else 0
recall = tp / (tp + fn) if (tp + fn) > 0 else 0
f1_score = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0

print(f"\nMétricas adicionales:")
print(f"Precision: {precision:.4f}")
print(f"Recall: {recall:.4f}")
print(f"F1-Score: {f1_score:.4f}")

# Información sobre el dataset
print(f"\nINFORMACIÓN DEL DATASET:")
print(f"Tamaño total: {len(df_clean)} muestras")
print(f"Características utilizadas: {len(columnas_numericas)}")
print(f"Distribución de clases:")
print(df_clean['satisfaction'].value_counts())


