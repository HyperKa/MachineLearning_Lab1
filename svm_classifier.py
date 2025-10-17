# svm_classifier.py
import numpy as np
from kernels import linear_kernel, polynomial_kernel, rbf_kernel, sigmoid_kernel


class SVMClassifier:
    def __init__(self, kernel='rbf', C=1.0, max_iter=1000, tol=1e-3, **kernel_params):
        self.C = C                # Параметр регуляризации
        self.max_iter = max_iter  # Максимальное число итераций
        self.tol = tol            # Допуск сходимости

        # Словарь для выбора ядра
        kernel_functions = {
            'linear': linear_kernel,
            'poly': lambda x1, x2: polynomial_kernel(x1, x2, **kernel_params),
            'rbf': lambda x1, x2: rbf_kernel(x1, x2, **kernel_params),
            'sigmoid': lambda x1, x2: sigmoid_kernel(x1, x2, **kernel_params)
        }
        self.kernel = kernel_functions[kernel]

        # Результаты обучения
        self.alphas = None
        self.sv_X = None
        self.sv_y = None
        self.b = 0

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.alphas = np.zeros(n_samples)  # Массив нулей размером n_samples

        # Генерация ядра
        K = self.kernel(X, X)

        for _ in range(self.max_iter):
            alpha_prev = np.copy(self.alphas)
            for i in range(n_samples):
                # Выбор j случайно, но не равное i на текущей итерации
                j_list = list(range(n_samples))  # генерация списка от 0 до j_list
                j_list.pop(i)
                j = np.random.choice(j_list)

                # Если метки разные, вычисление границ L и H
                if y[i] != y[j]:
                    L = max(0, self.alphas[j] - self.alphas[i])
                    H = min(self.C, self.C + self.alphas[j] - self.alphas[i])
                else:
                    L = max(0, self.alphas[i] + self.alphas[j] - self.C)
                    H = min(self.C, self.alphas[i] + self.alphas[j])

                if L == H:
                    continue

                # Вычисляем ошибку для i и j
                f_i = np.sum(self.alphas * y * K[:, i]) + self.b    # Текущее предсказание
                E_i = f_i - y[i]                                    # Ошибка = предсказание - метка

                f_j = np.sum(self.alphas * y * K[:, j]) + self.b
                E_j = f_j - y[j]

                # Обновляем alpha_j
                eta = 2 * K[i, j] - K[i, i] - K[j, j]
                if eta >= 0:
                    continue

                alpha_j_old = self.alphas[j]
                self.alphas[j] -= y[j] * (E_i - E_j) / eta
                self.alphas[j] = np.clip(self.alphas[j], L, H)  # Ограничение значения alphas[j] сверху и снизу

                # Обновление alpha_i
                alpha_i_old = self.alphas[i]
                self.alphas[i] += y[i] * y[j] * (alpha_j_old - self.alphas[j])

                # Обновление b
                b1 = self.b - E_i - y[i] * (self.alphas[i] - alpha_i_old) * K[i, i] - y[j] * (
                            self.alphas[j] - alpha_j_old) * K[i, j]
                b2 = self.b - E_j - y[i] * (self.alphas[i] - alpha_i_old) * K[i, j] - y[j] * (
                            self.alphas[j] - alpha_j_old) * K[j, j]

                if 0 < self.alphas[i] < self.C:
                    self.b = b1
                elif 0 < self.alphas[j] < self.C:
                    self.b = b2
                else:
                    self.b = (b1 + b2) / 2

            # Проверка на сходимость
            if np.linalg.norm(self.alphas - alpha_prev) < self.tol:  # Если норма меньше 0.00001 между векторами, опт. рез.
                break

        # Сохраняем только опорные векторы
        sv_mask = self.alphas > 1e-5
        self.sv_X = X[sv_mask]               # координаты опорных векторов со значимой альфа
        self.sv_y = y[sv_mask]               # значение для метки
        self.alphas = self.alphas[sv_mask]   # Сохренение ненулевых альфа

    def _decision_function(self, X):
        return np.dot(self.alphas * self.sv_y, self.kernel(self.sv_X, X)) + self.b

    def predict(self, X):
        return np.sign(self._decision_function(X))