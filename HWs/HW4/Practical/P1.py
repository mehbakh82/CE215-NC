import numpy as np
import matplotlib.pyplot as plt


# Define the system of non-linear equations
def system_equations(vars):
    x, y, z = vars
    eq1 = x**3 + y - 10
    eq2 = np.exp(-x) + np.sin(z) - 1
    eq3 = y**2 - z + 2
    return np.array([eq1, eq2, eq3])


# Define the Jacobian matrix
def jacobian_matrix(vars):
    x, y, z = vars
    dfdx = 3*x**2
    dfdy = 1
    dfdz = 0
    dgdx = -np.exp(-x)
    dgdy = 0
    dgdz = np.cos(z)
    dwdx = 0
    dwdy = 2*y
    dwdz = -1
    return np.array([[dfdx, dfdy, dfdz],
                     [dgdx, dgdy, dgdz],
                     [dwdx, dwdy, dwdz]])


# Implement the Newton-Raphson method
def newton_raphson(initial_guess, tolerance=1e-6, max_iterations=1000):
    vars_values = np.array(initial_guess, dtype=float)
    iteration = 0
    x_values, y_values, z_values = [], [], []

    while iteration < max_iterations:
        f_values = system_equations(vars_values)
        jacobian = jacobian_matrix(vars_values)
        delta_vars = np.linalg.solve(jacobian, -f_values)
        vars_values += delta_vars

        x_values.append(vars_values[0])
        y_values.append(vars_values[1])
        z_values.append(vars_values[2])

        if np.linalg.norm(delta_vars) < tolerance:
            break

        iteration += 1

    return x_values, y_values, z_values


# Set initial guess
initial_guess = [1, 1, 1]

# Apply Newton-Raphson method
x_values, y_values, z_values = newton_raphson(initial_guess)

# Plot the convergence
iterations = range(1, len(x_values) + 1)

plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.plot(iterations, x_values, marker='o')
plt.title('Convergence of x')
plt.xlabel('Iterations')
plt.ylabel('x')

plt.subplot(1, 3, 2)
plt.plot(iterations, y_values, marker='o')
plt.title('Convergence of y')
plt.xlabel('Iterations')
plt.ylabel('y')

plt.subplot(1, 3, 3)
plt.plot(iterations, z_values, marker='o')
plt.title('Convergence of z')
plt.xlabel('Iterations')
plt.ylabel('z')

plt.tight_layout()
plt.show()


# Define the non-linear ODE system
def ode_system(t, vars):
    x, y, z = vars
    dxdt = y * z - x
    dydt = x**2 - np.cos(z)
    dzdt = np.exp(-y) - x * z
    return np.array([dxdt, dydt, dzdt])


# Numerical methods implementation
def euler_method(initial_conditions, dt, num_steps):
    time_values = np.arange(0, num_steps * dt, dt)
    vars_values = np.zeros((num_steps, 3))
    vars_values[0] = initial_conditions

    for i in range(1, num_steps):
        vars_values[i] = vars_values[i-1] + dt * ode_system(time_values[i-1], vars_values[i-1])

    return time_values, vars_values


def improved_euler_method(initial_conditions, dt, num_steps):
    time_values = np.arange(0, num_steps * dt, dt)
    vars_values = np.zeros((num_steps, 3))
    vars_values[0] = initial_conditions

    for i in range(1, num_steps):
        k1 = ode_system(time_values[i-1], vars_values[i-1])
        k2 = ode_system(time_values[i-1] + dt, vars_values[i-1] + dt * k1)
        vars_values[i] = vars_values[i-1] + 0.5 * dt * (k1 + k2)

    return time_values, vars_values


def runge_kutta_4th_order_method(initial_conditions, dt, num_steps):
    time_values = np.arange(0, num_steps * dt, dt)
    vars_values = np.zeros((num_steps, 3))
    vars_values[0] = initial_conditions

    for i in range(1, num_steps):
        k1 = ode_system(time_values[i-1], vars_values[i-1])
        k2 = ode_system(time_values[i-1] + 0.5 * dt, vars_values[i-1] + 0.5 * dt * k1)
        k3 = ode_system(time_values[i-1] + 0.5 * dt, vars_values[i-1] + 0.5 * dt * k2)
        k4 = ode_system(time_values[i-1] + dt, vars_values[i-1] + dt * k3)
        vars_values[i] = vars_values[i-1] + (dt / 6) * (k1 + 2 * k2 + 2 * k3 + k4)

    return time_values, vars_values


# Set initial conditions from Newton-Raphson method
initial_conditions_newton = [x_values[-1], y_values[-1], z_values[-1]]

# Set time step and number of steps
dt = 0.1
num_steps = int(10 / dt)

# Apply numerical methods
time_euler, vars_euler = euler_method(initial_conditions_newton, dt, num_steps)
time_improved_euler, vars_improved_euler = improved_euler_method(initial_conditions_newton, dt, num_steps)
time_rk4, vars_rk4 = runge_kutta_4th_order_method(initial_conditions_newton, dt, num_steps)

# Plot the results
plt.figure(figsize=(15, 5))

plt.subplot(1, 3, 1)
plt.plot(time_euler, vars_euler[:, 0], label='Euler')
plt.plot(time_improved_euler, vars_improved_euler[:, 0], label='Improved Euler')
plt.plot(time_rk4, vars_rk4[:, 0], label='RK4')
plt.title('Change in x over time')
plt.xlabel('Time')
plt.ylabel('x')
plt.legend()

plt.subplot(1, 3, 2)
plt.plot(time_euler, vars_euler[:, 1], label='Euler')
plt.plot(time_improved_euler, vars_improved_euler[:, 1], label='Improved Euler')
plt.plot(time_rk4, vars_rk4[:, 1], label='RK4')
plt.title('Change in y over time')
plt.xlabel('Time')
plt.ylabel('y')
plt.legend()

plt.subplot(1, 3, 3)
plt.plot(time_euler, vars_euler[:, 2], label='Euler')
plt.plot(time_improved_euler, vars_improved_euler[:, 2], label='Improved Euler')
plt.plot(time_rk4, vars_rk4[:, 2], label='RK4')
plt.title('Change in z over time')
plt.xlabel('Time')
plt.ylabel('z')
plt.legend()

plt.tight_layout()
plt.show()

# Show final values at t = 10
final_values_euler = vars_euler[-1]
final_values_improved_euler = vars_improved_euler[-1]
final_values_rk4 = vars_rk4[-1]

print("Final values at t = 10:")
print("Euler's Method: ", final_values_euler)
print("Improved Euler's Method: ", final_values_improved_euler)
print("4th Order Runge-Kutta Method: ", final_values_rk4)
