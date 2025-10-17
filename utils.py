# utils.py
import numpy as np
import matplotlib.pyplot as plt


def plot_decision_boundary(model, X, y):
    """
    Строит границу решений для модели. Работает только для 2D-признаков.
    """
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.02),
                         np.arange(y_min, y_max, 0.02))

    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    plt.contourf(xx, yy, Z, alpha=0.3)
    plt.scatter(X[:, 0], X[:, 1], c=y, alpha=0.8)

    # Выделяем опорные векторы, если они есть в модели
    if hasattr(model, 'sv_X') and model.sv_X is not None:
        plt.scatter(model.sv_X[:, 0], model.sv_X[:, 1], s=100,
                    linewidth=1, facecolors='none', edgecolors='k', label='Support Vectors')
        plt.legend()

    plt.title("Decision Boundary")
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.show()