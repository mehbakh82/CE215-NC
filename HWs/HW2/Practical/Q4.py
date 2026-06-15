import sympy as sp


def newton_raphson_taylor(f, x0, max_iter=100, tol=1e-6):
    x = sp.symbols('x')
    df = sp.diff(f, x)
    f_prime = sp.lambdify(x, df, 'numpy')
    f_func = sp.lambdify(x, f, 'numpy')

    for _ in range(max_iter):
        x0 = x0 - f_func(x0) / f_prime(x0)
        if abs(f_func(x0)) < tol:
            return x0

    raise ValueError("Newton-Raphson method did not converge within the specified number of iterations.")


x = sp.symbols('x')
f = sp.cos(x) + 4*x - 2

taylor_expansion_1 = sp.series(f, x, -3, 10).removeO()
root_1_taylor = newton_raphson_taylor(taylor_expansion_1, -3)

taylor_expansion_2 = sp.series(f, x, 4, 10).removeO()
root_2_taylor = newton_raphson_taylor(taylor_expansion_2, 4)

taylor_expansion_3 = sp.series(f, x, 7, 10).removeO()
root_3_taylor = newton_raphson_taylor(taylor_expansion_3, 7)

root_1_exact = sp.nsolve(f, -3)
root_2_exact = sp.nsolve(f, 4)
root_3_exact = sp.nsolve(f, 7)

print(f"Root at x = -3 (Taylor): {root_1_taylor: .6f}, Exact: {root_1_exact: .6f}")
print(f"Root at x = 4 (Taylor): {root_2_taylor: .6f}, Exact: {root_2_exact: .6f}")
print(f"Root at x = 7 (Taylor): {root_3_taylor: .6f}, Exact: {root_3_exact: .6f}")
