import numpy as np
import matplotlib.pyplot as plt


def arbitrary_function(x):
    return np.sin(2 * np.pi * x) + 0.5 * x + np.random.normal(0, 0.2, len(x))


np.random.seed(0)
x_data = np.linspace(0, 2, 50)
y_data = arbitrary_function(x_data)


def fit_polynomial(x, y, degree=5):
    n = len(x)
    X = np.vander(x, degree + 1, increasing=True)

    A = np.dot(X.T, X)
    b = np.dot(X.T, y)
    coefficients = np.linalg.solve(A, b)

    return coefficients


coefficients = fit_polynomial(x_data, y_data)


def fitted_polynomial(x, coefficients):
    return np.polyval(coefficients[::-1], x)


plt.scatter(x_data, y_data, label='Data')
x_fit = np.linspace(0, 2, 100)
y_fit = fitted_polynomial(x_fit, coefficients)
plt.plot(x_fit, y_fit, label='Fitted Curve', color='red')
plt.legend()
plt.xlabel('x')
plt.ylabel('y')
plt.title('Arbitrary Function and Fitted Curve')
plt.show()


selected_points = [10, 20, 30, 40, 49]
for i in selected_points:
    x_point = x_data[i]
    y_point_actual = y_data[i]
    y_point_predicted = fitted_polynomial(x_point, coefficients)
    relative_error = (y_point_actual - y_point_predicted)
    print(
        f"Point {i + 1}: Actual={y_point_actual:.2f}, Predicted={y_point_predicted:.2f}, Relative Error={relative_error:.2f}")
