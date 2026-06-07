import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

G = 1.0
M = 1.0
c = 10.0
beta = 0.5
v_sun = beta * c

def acceleration(t, y):
    r = y[:3]
    tr = t - np.linalg.norm(r - [v_sun*t, 0, 0]) / c
    for _ in range(6):
        rs_ret = [v_sun * tr, 0, 0]
        tr = t - np.linalg.norm(r - rs_ret) / c
    rs_ret = [v_sun * tr, 0, 0]
    r_rel = r - rs_ret
    a = -G * M * r_rel / (np.linalg.norm(r_rel)**3 + 1e-12)
    return [*y[3:], *a]

R0 = 1.0
v_orb = np.sqrt(G * M / R0)
y0 = [R0, 0.0, 0.0, v_sun, v_orb, 0.0]

t_span = (0.0, 20.0)
t_eval = np.linspace(0, 20, 4000)
sol = solve_ivp(acceleration, t_span, y0, t_eval=t_eval, method='RK45', rtol=1e-8)

t = sol.t
x_lab = sol.y[0]
y_lab = sol.y[1]
x_sun_lab = v_sun * t

x_comov = x_lab - v_sun * t
y_comov = y_lab

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

ax1.plot(x_lab, y_lab, 'b-')
ax1.plot(x_sun_lab, np.zeros_like(t), 'r--')
ax1.plot(0, 0, 'ro')
ax1.set_title(f'Lab frame S (v/c={beta})')
ax1.set_xlabel('x'); ax1.set_ylabel('y')
ax1.axis('equal'); ax1.grid(True)

ax2.plot(x_comov, y_comov, 'b-')
ax2.plot(0, 0, 'ro')
ax2.set_title(f'Galilean comoving frame S\' (v/c={beta})')
ax2.set_xlabel("x'"); ax2.set_ylabel("y'")
ax2.axis('equal'); ax2.grid(True)

plt.tight_layout()
plt.show()
