import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

G = 1.0; M = 1.0; c = 10.0
beta = 0.5                     # "Lorentz Factor"
v_sun = beta * c

def acceleration(t, y):
    r = y[:3]
    # Iteration
    tr = t - np.linalg.norm(r - [v_sun*t, 0, 0]) / c
    for _ in range(6):
        rs_ret = [v_sun * tr, 0, 0]
        tr = t - np.linalg.norm(r - rs_ret) / c
    rs_ret = [v_sun * tr, 0, 0]
    r_rel = r - rs_ret
    a = -G * M * r_rel / (np.linalg.norm(r_rel)**3 + 1e-12)
    return [*y[3:], *a]

t_span = (0, 20)
y0 = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0]
sun = solve_ivp(acceleration, t_span, y0, t_eval=np.linspace(0,20,2000), rtol=1e-8)

# Galilean Transformation
x_gal = sun.y[0] - v_sun * sun.t
y_gal = sun.y[1]

plt.figure(figsize=(6,6))
plt.plot(x_gal, y_gal)
plt.plot(0,0,'ro')
plt.axis('equal')
plt.title(f'Galilean System Orbit (v/c={beta})')
plt.xlabel("x'"); plt.ylabel("y'")
plt.show()
