import numpy as np
import matplotlib.pyplot as plt


def natural_cubic_spline(x, y):
    n = len(x)
    h = np.diff(x)

    matrix = np.zeros((n, n))
    matrix[0, 0] = 1
    matrix[-1, -1] = 1
    for i in range(1, n - 1):
        matrix[i, i - 1] = h[i - 1]
        matrix[i, i] = 2 * (h[i - 1] + h[i])
        matrix[i, i + 1] = h[i]

    rhs = np.zeros(n)
    for i in range(1, n - 1):
        rhs[i] = 3 * ((y[i + 1] - y[i]) / h[i] - (y[i] - y[i - 1]) / h[i - 1])

    second_derivatives = np.linalg.solve(matrix, rhs)

    a = np.zeros(n - 1)
    b = np.zeros(n - 1)
    c = np.zeros(n - 1)
    d = np.zeros(n - 1)

    for i in range(n - 1):
        a[i] = (second_derivatives[i + 1] - second_derivatives[i]) / (6 * h[i])
        b[i] = second_derivatives[i] / 2
        c[i] = (y[i + 1] - y[i]) / h[i] - (2 * h[i] * second_derivatives[i] + h[i] * second_derivatives[i + 1]) / 6
        d[i] = y[i]

    return d, c, b, a


def plot_cubic_spline(x, y, a, b, c, d, title='Natural Cubic Spline Interpolation'):
    plt.scatter(x, y, label='Noisy Data Points')

    for i in range(len(a)):
        x_vals = np.linspace(x[i], x[i + 1], 100)
        y_vals = a[i] * (x_vals - x[i]) ** 3 + b[i] * (x_vals - x[i]) ** 2 + c[i] * (x_vals - x[i]) + d[i]
        plt.plot(x_vals, y_vals, label=f'Segment {i + 1}')

    plt.title(title)
    plt.xlabel('x')
    plt.ylabel('y')
    plt.legend()
    plt.show()


x = np.array([0, 1, 2, 3, 4, 5, 6, 7])
y = np.array([2.1, 3.4, 4.0, 3.5, 2.2, 1.8, 1.4, 0.8])

d, c, b, a = natural_cubic_spline(x, y)

np.random.seed(42)
noise = np.random.normal(0, 0.2, len(y))
y_noisy = y + noise

d_noisy, c_noisy, b_noisy, a_noisy = natural_cubic_spline(x, y_noisy)

plot_cubic_spline(x, y, a, b, c, d, title='Original Data and Cubic Spline')
plot_cubic_spline(x, y_noisy, a_noisy, b_noisy, c_noisy, d_noisy, title='Noisy Data and Cubic Spline')

'''
همانطور که مشاهده می‌کنیم، به داده های اصلی نویز رندوم اضافه کرده ایم و سپس درون یابی اسپلاین مکعبی که همان روش انتخاب شده بخش قبل بود را مجددا اجرا کرده ایم
'''