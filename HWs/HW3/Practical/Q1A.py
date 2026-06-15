def lagrange_interpolation(x, y, target_x):
    result = 0
    n = len(x)

    for i in range(n):
        term = y[i]
        for j in range(n):
            if j != i:
                term = term * (target_x - x[j]) / (x[i] - x[j])
        result += term

    return result


def newton_interpolation(x, y, target_x):
    n = len(x)

    divided_diff = y.copy()
    for i in range(1, n):
        for j in range(n - 1, i - 1, -1):
            divided_diff[j] = (divided_diff[j] - divided_diff[j - 1]) / (x[j] - x[j - i])

    result = divided_diff[n - 1]

    for i in range(n - 2, -1, -1):
        result = result * (target_x - x[i]) + divided_diff[i]

    return result


x = [1, 2, 2.5, 3, 4, 5, 6]
y = [0, 5, 7, 6.5, 2, 0, -3]

target_x1 = 3.4
target_x2 = 4.5

result_newton_x1 = newton_interpolation(x, y, target_x1)
result_newton_x2 = newton_interpolation(x, y, target_x2)

result_lagrange_x1 = lagrange_interpolation(x, y, target_x1)
result_lagrange_x2 = lagrange_interpolation(x, y, target_x2)

print(f"Lagrange's interpolation at x = {target_x1}: {result_lagrange_x1}")
print(f"Lagrange's interpolation at x = {target_x2}: {result_lagrange_x2}")
print(f"Newton's interpolation at x = {target_x1}: {result_newton_x1}")
print(f"Newton's interpolation at x = {target_x2}: {result_newton_x2}")

'''
همانطور که مشاهده می‌‌کنیم، هر دو روش دقت و کارایی مناسبی دارند، اما دقت روش نیوتون در محاسبه مقدار تابع در نقطه x = 4.5 بیشتر است
'''
