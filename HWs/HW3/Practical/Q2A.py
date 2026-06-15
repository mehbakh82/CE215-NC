import numpy as np
import matplotlib.pyplot as plt


x = np.array([0, 1, 2, 3, 4, 5, 6, 7])
y = np.array([2.1, 3.4, 4.0, 3.5, 2.2, 1.8, 1.4, 0.8])

n = len(x)
sum_x = sum(x)
sum_y = sum(y)
sum_x_squared = sum(xi**2 for xi in x)
sum_xy = sum(xi * yi for xi, yi in zip(x, y))

m = (n * sum_xy - sum_x * sum_y) / (n * sum_x_squared - sum_x**2)
h = (sum_y - m * sum_x) / n

print(f"Linear Fit: f(x) = {m} x + {h}")

A = np.column_stack([np.ones_like(x), x, x**2])

coefficients = np.linalg.inv(A.T @ A) @ A.T @ y

c, b, a = coefficients

print(f"Quadratic Fit: f(x) = {a} x^2 + {b} x + {c}")


plt.scatter(x, y, label='Original Data')
linear_fit = [m * xi + h for xi in x]
plt.plot(x, linear_fit, label='Linear Fit')
x_quadratic_fit = np.linspace(min(x), max(x), 100)
quadratic_fit = a*x_quadratic_fit**2 + b*x_quadratic_fit + c
plt.plot(x_quadratic_fit, quadratic_fit, label='Quadratic Fit')
plt.xlabel('x')
plt.ylabel('f(x)')
plt.legend()
plt.show()

'''
همانطور که مشاهده می‌کنیم، برازش چند جمله ای درجه دوم به داده ها، برازش بهتری را ارائه می‌دهد
'''