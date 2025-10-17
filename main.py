# main.py
import time
import numpy as np
from sklearn.datasets import load_breast_cancer, fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, mean_squared_error
from sklearn.svm import SVC, SVR
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt

# Импортируем ваши классы
from svm_classifier import SVMClassifier
from svm_regressor import SVMRegressor
from utils import plot_decision_boundary

# --- ЧАСТЬ 1: ЗАДАЧА КЛАССИФИКАЦИИ (Breast Cancer) ---
print("="*40)
print("     ЗАДАЧА КЛАССИФИКАЦИИ (Breast Cancer)    ")
print("="*40)

# Загрузка данных датасета опухолей
data_cls = load_breast_cancer()
X_cls, y_cls = data_cls.data, data_cls.target
y_cls = np.where(y_cls == 0, -1, 1)  # SVM требует метки +1 и -1, для этого и преобразование

# Функция для разделения данных - 70% данных на обучение, 30% на тест качества модели
X_train_cls, X_test_cls, y_train_cls, y_test_cls = train_test_split(
    X_cls, y_cls, test_size=0.3, random_state=42
)

# Обучение масштабировш=щика на основных и тестовых данных.
scaler_cls = StandardScaler()
X_train_cls = scaler_cls.fit_transform(X_train_cls)
X_test_cls = scaler_cls.transform(X_test_cls)

# Обучение и сравнение handle реализации
print("\n--- 1. Реализация SVMClassifier (RBF ядро) ---")
my_svm = SVMClassifier(kernel='sigmoid', C=10.0, gamma=0.01, max_iter=1000)
start_time = time.time()
my_svm.fit(X_train_cls, y_train_cls)                          # собственно обучение (объект, метка)
my_svm_time = time.time() - start_time
y_pred_my = my_svm.predict(X_test_cls)                        # предсказание на тестовых данных
my_accuracy = accuracy_score(y_test_cls, y_pred_my)           # сравнение предикта теста и основных данных
print(f"Точность: {my_accuracy:.4f}")
print(f"Время обучения: {my_svm_time:.4f} сек.")
print(f"Найдено опорных векторов: {len(my_svm.alphas)}")

# Сравнение с scikit-learn
print("\n--- 2. Реализация scikit-learn SVC (RBF ядро) ---")
sklearn_svc = SVC(kernel='sigmoid', C=10.0, gamma=0.01)
start_time = time.time()
sklearn_svc.fit(X_train_cls, y_train_cls)
sklearn_time = time.time() - start_time
y_pred_sklearn = sklearn_svc.predict(X_test_cls)
sklearn_accuracy = accuracy_score(y_test_cls, y_pred_sklearn)
print(f"Точность: {sklearn_accuracy:.4f}")
print(f"Время обучения: {sklearn_time:.4f} сек.")
print(f"Найдено опорных векторов: {sklearn_svc.n_support_.sum()}")

# Исследование гиперпараметров (ручной GridSearch)
print("\n--- 3. Подбор гиперпараметров для handle модели ---")
best_score = -1                                                         # Переменная дл зранения best точности
best_params = {}
param_grid = {'C': [1, 10, 100], 'gamma': [0.001, 0.01, 0.1]}           # Словарь со всеми параметрами
# Проход по всем гиперпараметрам и оценка лучшей точности
for C in param_grid['C']:
    for gamma in param_grid['gamma']:
        svm_model = SVMClassifier(kernel='sigmoid', C=C, gamma=gamma, max_iter=500)
        svm_model.fit(X_train_cls, y_train_cls)                         # Обучение
        score = accuracy_score(y_test_cls, svm_model.predict(X_test_cls))
        if score > best_score:
            best_score = score
            best_params = {'C': C, 'gamma': gamma}
print(f"Лучшая точность: {best_score:.4f} с параметрами: {best_params}")

# 1.5 Визуализация границы решений
print("\n--- 4. Визуализация границы решений ---")
pca = PCA(n_components=2)
X_train_2d = pca.fit_transform(X_train_cls)                             # Преобразование 30-ти измерений в 2
# Обучение лучшей модели на 2D данных для корректной визуализации
my_svm_2d = SVMClassifier(kernel='sigmoid', C=best_params['C'], gamma=best_params['gamma'])
my_svm_2d.fit(X_train_2d, y_train_cls)
plot_decision_boundary(my_svm_2d, X_train_2d, y_train_cls)              # построение гарфика


# --- ЧАСТЬ 2: ЗАДАЧА РЕГРЕССИИ (California Housing) ---
print("\n" + "="*40)
print("    ЗАДАЧА РЕГРЕССИИ (California Housing)    ")
print("="*40)

# Загрузка данных
data_reg = fetch_california_housing()
X_reg, y_reg = data_reg.data, data_reg.target
X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
    X_reg, y_reg, test_size=0.3, random_state=42
)
scaler_reg = StandardScaler()
X_train_reg = scaler_reg.fit_transform(X_train_reg)
X_test_reg = scaler_reg.transform(X_test_reg)

# handle реализация
print("\n--- 1. Моя реализация SVMRegressor (RBF ядро) ---")
my_svr = SVMRegressor(kernel='sigmoid', C=10.0, epsilon=0.1, gamma=0.1, max_iter=1000)
start_time = time.time()
# Для регрессии используем только часть данных, т.к. реализация медленная
sample_size = 200
my_svr.fit(X_train_reg[:sample_size], y_train_reg[:sample_size])
my_svr_time = time.time() - start_time
y_pred_my_svr = my_svr.predict(X_test_reg)
my_mse = mean_squared_error(y_test_reg, y_pred_my_svr)
print(f"Mean Squared Error (MSE): {my_mse:.4f}")
print(f"Время обучения: {my_svr_time:.4f} сек.")

# Сравнение с scikit-learn SVR
print("\n--- 2. Реализация scikit-learn SVR (RBF ядро) ---")
sklearn_svr = SVR(kernel='sigmoid', C=10.0, epsilon=0.1, gamma=0.1)
start_time = time.time()
sklearn_svr.fit(X_train_reg, y_train_reg)
sklearn_svr_time = time.time() - start_time
y_pred_sklearn_svr = sklearn_svr.predict(X_test_reg)
sklearn_mse = mean_squared_error(y_test_reg, y_pred_sklearn_svr)
print(f"Mean Squared Error (MSE): {sklearn_mse:.4f}")
print(f"Время обучения: {sklearn_svr_time:.4f} сек.")