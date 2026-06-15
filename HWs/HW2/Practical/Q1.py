import numpy as np


def lagrange_interpolation(x_values, y_values, target_x):
    result = 0
    n = len(x_values)

    for i in range(n):
        term = y_values[i]
        for j in range(n):
            if j != i:
                term = term * (target_x - x_values[j]) / (x_values[i] - x_values[j])
        result += term

    return result


def newton_interpolation(x_values, y_values, target_x):
    n = len(x_values)

    divided_diff = y_values.copy()
    for i in range(1, n):
        for j in range(n - 1, i - 1, -1):
            divided_diff[j] = (divided_diff[j] - divided_diff[j - 1]) / (x_values[j] - x_values[j - i])

    result = divided_diff[n - 1]

    for i in range(n - 2, -1, -1):
        result = result * (target_x - x_values[i]) + divided_diff[i]

    return result


x_values_1 = np.array([2, 3, 5, 8, 10])
y_values_1 = np.sin(x_values_1) + np.sqrt(1 + x_values_1)
target_x_1 = 6.5
actual_value_1 = np.sin(target_x_1) + np.sqrt(1 + target_x_1)

lagrange_result_1 = lagrange_interpolation(x_values_1, y_values_1, target_x_1)
newton_result_1 = newton_interpolation(x_values_1, y_values_1, target_x_1)

x_values_2 = np.array([5, 7, 9, 11])
y_values_2 = 1 / (1 - x_values_2)
target_x_2 = 8
actual_value_2 = 1 / (1 - target_x_2)

lagrange_result_2 = lagrange_interpolation(x_values_2, y_values_2, target_x_2)
newton_result_2 = newton_interpolation(x_values_2, y_values_2, target_x_2)

print("Example 1:")
print("Actual value:", actual_value_1)
print("Lagrange interpolation result:", lagrange_result_1)
print("Newton's divided differences interpolation result:", newton_result_1)
print()
print("Example 2:")
print("Actual value:", actual_value_2)
print("Lagrange interpolation result:", lagrange_result_2)
print("Newton's divided differences interpolation result:", newton_result_2)
