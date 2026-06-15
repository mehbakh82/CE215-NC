import numpy as np
import matplotlib.pyplot as plt


# Define the fixed point iteration method
def fixed_point_iteration(g, x0, tolerance=1e-6, max_iterations=1000):
    x_values = [x0]

    for i in range(1, max_iterations + 1):
        x = g(x_values[-1])
        x_values.append(x)

        if abs(x_values[-1] - x_values[-2]) < tolerance:
            break

    return x_values


# Define the functions and their derivatives
def g1(x):
    return (1 / 3) * x ** 2 + (2 / 3)


def g1_prime(x):
    return (2 / 3) * x


def g2(x):
    return np.sqrt(3 * x - 2)


def g2_prime(x):
    return 3 / (2 * np.sqrt(3 * x - 2))


def g3(x):
    return 3 - 2 / x


def g3_prime(x):
    return 2 / x ** 2


# Perform Fixed Point Iteration and visualize the results
x0 = 3
root = 2

x_values_1 = fixed_point_iteration(g1, x0)
plt.plot(x_values_1, label='$g_1(x)$')

x_values_2 = fixed_point_iteration(g2, x0)
plt.plot(x_values_2, label='$g_2(x)$')

x_values_3 = fixed_point_iteration(g3, x0)
plt.plot(x_values_3, label='$g_3(x)$')

# Plot the root for reference
plt.axhline(y=root, color='r', linestyle='--', label='Root')

plt.xlabel('Iteration')
plt.ylabel('Value of $x$')
plt.legend()
plt.show()

# Explanation:

"""
Predictions based on Derivative Analysis:
for g1(x), |g1'(2)| = 4/3 > 1, so g1(x) might not converge locally
for g2(x), |g2'(2)| = 3/(2*sqrt(2)) < 1, so g2(x) is expected to converge locally
for g3(x), |g3'(2)| = 1/2 < 1, so g3(x) is expected to converge locally

Actual Iteration Results:
for g1(x), the iteration results for g1(x) show that it diverges. This aligns with the prediction based on derivative
analysis.
for g2(x), the iteration results for g2(x) show that it converges. This aligns with the prediction based on derivative 
analysis.
for g3(x), the iteration results for g3(x) show that it converges. This aligns with the prediction based on derivative 
analysis.

Discussion:
The derivative analysis provides a useful criterion for predicting convergence behavior. However, it's important to note
that the actual behavior might be influenced by factors like the choice of initial value(x0). In conclusion, while
derivative analysis provides valuable insights, actual implementation results and considerations such as initial values
play a crucial role in understanding the convergence behavior of Fixed Point Iteration methods.
"""
