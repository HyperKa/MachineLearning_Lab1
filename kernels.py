# kernels.py
import numpy as np


def linear_kernel(x1, x2):
    """ Линейное ядро: K(x, y) = x · y """
    return np.dot(x1, x2.T)


def polynomial_kernel(x1, x2, d=3, gamma=None, c=1):
    """
    Полиномиальное ядро: K(x, y) = (gamma * x·y + c)^d
    """
    if gamma is None:
        gamma = 1.0 / x1.shape[1]  # автоматический подбор gamma

    return (gamma * np.dot(x1, x2.T) + c) ** d


def rbf_kernel(x1, x2, gamma=0.1):
    """
    RBF (Гауссово) ядро: K(x, y) = exp(-γ ||x - y||^2)
    Используем эффективное вычисление без циклов.
    """
    if x1.ndim == 1: x1 = x1.reshape(1, -1)
    if x2.ndim == 1: x2 = x2.reshape(1, -1)

    # ||x - y||^2 = ||x||^2 - 2x·y + ||y||^2
    # Форма (n1, 1) + (n2, none) преобразуется в (n1, 1) + (1, n2)
    dist_sq = np.sum(x1 ** 2, axis=1).reshape(-1, 1) + np.sum(x2 ** 2, axis=1) - 2 * np.dot(x1, x2.T)
    return np.exp(-gamma * dist_sq)


def sigmoid_kernel(x1, x2, gamma=0.01, c=1):
    """ Сигмоидальное ядро: K(x, y) = tanh(gamma * x · y + c) """
    return np.tanh(gamma * np.dot(x1, x2.T) + c)

