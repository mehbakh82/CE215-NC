import numpy as np
import sympy as sp
import matplotlib.pyplot as plt

x = sp.symbols('x')
f = sp.sin(x) + 5*sp.sqrt(x) - 10

a = 7

f_prime = sp.diff(f, x)
f_double_prime = sp.diff(f_prime, x)
f_triple_prime = sp.diff(f_double_prime, x)

f_a = f.subs(x, a)
f_prime_a = f_prime.subs(x, a)
f_double_prime_a = f_double_prime.subs(x, a)
f_triple_prime_a = f_triple_prime.subs(x, a)

taylor_expansion = f_a + f_prime_a*(x - a) + f_double_prime_a/2*(x - a)**2 + f_triple_prime_a/6*(x - a)**3

error_term = sp.Abs(f_triple_prime.subs(x, a + 1)*(10 - a)**4 / sp.factorial(4))

order = 3
while error_term > 0.01:
    order += 1
    taylor_expansion += sp.diff(f, x, order).subs(x, a)/sp.factorial(order)*(x - a)**order
    error_term = sp.Abs(sp.diff(f, x, order + 1).subs(x, a + 1)*(10 - a)**(order + 1) / sp.factorial(order + 1))

result_at_x_10 = taylor_expansion.subs(x, 10)

print(f'Taylor Expansion up to order {order}:{taylor_expansion}')
print(f'Result at x = 10: {result_at_x_10}')
print()


x = sp.symbols('x')
g = sp.exp(x / 5) + sp.exp(-x)

a = 0

g_prime = sp.diff(g, x)
g_double_prime = sp.diff(g_prime, x)
g_triple_prime = sp.diff(g_double_prime, x)

g_a = g.subs(x, a)
g_prime_a = g_prime.subs(x, a)
g_double_prime_a = g_double_prime.subs(x, a)
g_triple_prime_a = g_triple_prime.subs(x, a)

taylor_expansion = g_a + g_prime_a*(x - a) + g_double_prime_a/2*(x - a)**2 + g_triple_prime_a/6*(x - a)**3

error_term = sp.Abs(g_triple_prime.subs(x, a + 1)*(3 - a)**4 / sp.factorial(4))

order = 3
while error_term > 0.01:
    order += 1
    taylor_expansion += sp.diff(g, x, order).subs(x, a)/sp.factorial(order)*(x - a)**order
    error_term = sp.Abs(sp.diff(g, x, order + 1).subs(x, a + 1)*(3 - a)**(order + 1) / sp.factorial(order + 1))

result_at_x_3 = taylor_expansion.subs(x, 3)

print(f'Taylor Expansion up to order {order}: {taylor_expansion}')
print(f'Result at x = 3: {result_at_x_3}')


x1 = sp.symbols('x')
f1 = sp.sin(x1) + 5*sp.sqrt(x1) - 10
a1 = 7
taylor_expansion1 = sp.series(f1, x1, a1, 6).removeO()

x2 = sp.symbols('x')
g2 = sp.exp(x2 / 5) + sp.exp(-x2)
a2 = 0
taylor_expansion2 = sp.series(g2, x2, a2, 6).removeO()

f1_num = sp.lambdify(x1, f1, 'numpy')
taylor_expansion1_num = sp.lambdify(x1, taylor_expansion1, 'numpy')

g2_num = sp.lambdify(x2, g2, 'numpy')
taylor_expansion2_num = sp.lambdify(x2, taylor_expansion2, 'numpy')

x_values1 = np.linspace(0, 15, 400)
x_values2 = np.linspace(-2, 5, 400)

f1_values = f1_num(x_values1)
taylor1_values = taylor_expansion1_num(x_values1)

g2_values = g2_num(x_values2)
taylor2_values = taylor_expansion2_num(x_values2)

plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(x_values1, f1_values, label='Original Function')
plt.plot(x_values1, taylor1_values, label='Taylor Expansion', linestyle='--')
plt.title('Function and Taylor Expansion')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()

plt.subplot(1, 2, 2)
plt.plot(x_values2, g2_values, label='Original Function')
plt.plot(x_values2, taylor2_values, label='Taylor Expansion', linestyle='--')
plt.title('Function and Taylor Expansion')
plt.xlabel('x')
plt.ylabel('y')
plt.legend()

plt.tight_layout()
plt.show()

