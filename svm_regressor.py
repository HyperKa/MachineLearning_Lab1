# svm_regressor.py
import numpy as np
from kernels import linear_kernel, polynomial_kernel, rbf_kernel, sigmoid_kernel


class SVMRegressor:
    def __init__(self, kernel='rbf', C=1.0, epsilon=0.1, max_iter=2000, tol=1e-4, **kernel_params):
        """
        Инициализация SVR.
        :param C: Параметр регуляризации.
        :param epsilon: Ширина "трубки нечувствительности". Ошибки меньше epsilon игнорируются.
        """
        self.C = C
        self.epsilon = epsilon
        self.max_iter = max_iter
        self.tol = tol

        # Словарь для выбора ядра
        kernel_functions = {
            'linear': linear_kernel,
            'poly': lambda x1, x2: polynomial_kernel(x1, x2, **kernel_params),
            'rbf': lambda x1, x2: rbf_kernel(x1, x2, **kernel_params),
            'sigmoid': lambda x1, x2: sigmoid_kernel(x1, x2, **kernel_params)
        }
        self.kernel = kernel_functions[kernel]

        # Результаты обучения
        self.betas = None  # Единый массив: betas = alphas - alphas_star
        self.sv_X = None
        self.b = 0

    def fit(self, X, y):
        n_samples, n_features = X.shape
        self.betas = np.zeros(n_samples)

        K = self.kernel(X, X)

        for _ in range(self.max_iter):
            betas_prev = np.copy(self.betas)

            for i in range(n_samples):
                # 1. Вычисляем ошибку E_i = f(x_i) - y_i
                # f(x_i) = Σ (beta_j * K(x_j, x_i)) + b
                f_i = np.dot(self.betas, K[:, i]) + self.b
                E_i = f_i - y[i]

                # Проверка на нарушение условий ККТ
                # Точка нарушает условия, если она находится за пределами epsilon-трубки,
                # а ее множитель Лагранжа еще не на границе C. Если ошибка мала и бета около нуля || точка выше трубки || точка ниже трубки
                if not ((abs(E_i) < self.epsilon and abs(self.betas[i]) < self.tol) or
                        (E_i > self.epsilon and self.betas[i] >= self.C - self.tol) or
                        (E_i < -self.epsilon and self.betas[i] <= -self.C + self.tol)):

                    # Выбор второго множителя j случайным образом
                    j = np.random.choice(list(range(i)) + list(range(i + 1, n_samples)))

                    f_j = np.dot(self.betas, K[:, j]) + self.b
                    E_j = f_j - y[j]

                    # 4. Сохраняем старые значения
                    beta_i_old, beta_j_old = self.betas[i], self.betas[j]

                    # 5. Вычисляем η (эта)
                    eta = K[i, i] + K[j, j] - 2 * K[i, j]
                    if eta <= 0:
                        continue

                    # Обновление бета аля классификатор, но без * y
                    beta_j_new = beta_j_old + (E_i - E_j) / eta

                    # Нахождение верхней и нижней границ для beta_j. Сумма beta_i + beta_j фикс.
                    S = beta_i_old + beta_j_old
                    L = max(-self.C, S - self.C)
                    H = min(self.C, S + self.C)

                    # 8. Обрезаем beta_j
                    beta_j_new = np.clip(beta_j_new, L, H)

                    # 9. Обновляем beta_i
                    beta_i_new = S - beta_j_new

                    self.betas[i] = beta_i_new
                    self.betas[j] = beta_j_new

                    # 10. Обновляем смещение b
                    b1 = self.b - E_i - (beta_i_new - beta_i_old) * K[i, i] - (beta_j_new - beta_j_old) * K[i, j]
                    b2 = self.b - E_j - (beta_i_new - beta_i_old) * K[i, j] - (beta_j_new - beta_j_old) * K[j, j]

                    if -self.C < beta_i_new < self.C:
                        self.b = b1
                    elif -self.C < beta_j_new < self.C:
                        self.b = b2
                    else:
                        self.b = (b1 + b2) / 2

            # Проверка на сходимость
            if np.linalg.norm(self.betas - betas_prev) < self.tol:
                break

        # Сохраняем только опорные векторы (те, для которых beta != 0)
        sv_mask = np.abs(self.betas) > 1e-5
        self.sv_X = X[sv_mask]
        self.betas = self.betas[sv_mask]
        # Сохраняем исходные y для опорных векторов, может понадобиться для анализа
        self.sv_y = y[sv_mask]

    def predict(self, X):
        """ Предсказание значений для новых данных """
        if self.sv_X is None:
            raise RuntimeError("Модель SVR еще не обучена. Вызовите метод fit().")

        # Предсказание = Σ (beta_i * K(sv_i, x_new)) + b
        return np.dot(self.betas, self.kernel(self.sv_X, X)) + self.b