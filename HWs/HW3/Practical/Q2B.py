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


x = np.array([0, 1, 2, 3, 4, 5, 6, 7])
y = np.array([2.1, 3.4, 4.0, 3.5, 2.2, 1.8, 1.4, 0.8])

d, c, b, a = natural_cubic_spline(x, y)

for i in range(len(d)):
    print(f"Segment {i + 1}: {a[i]} x^3 + {b[i]} x^2 + {c[i]} x + {d[i]}")

plt.scatter(x, y, label='Data Points')

for i in range(len(a)):
    x_vals = np.linspace(x[i], x[i + 1], 100)
    y_vals = a[i] * (x_vals - x[i]) ** 3 + b[i] * (x_vals - x[i]) ** 2 + c[i] * (x_vals - x[i]) + d[i]
    plt.plot(x_vals, y_vals, label=f'Segment {i + 1}')

plt.title('Natural Cubic Spline Interpolation')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()
plt.show()

'''
همانطور که مشاهده می‌کنیم، روش درون یابی اسپلاین مکعبی پیاده سازی شده است که یکی از روش های درون یابی می‌باشد و روشی برای برازش نیست، بنابراین این دو روش با یکدیگر قابل مقایسه نیستند و هرکدام کاربرد خاص خود را دارند
'''