# Reimporting after kernel reset
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp

# --- Système du double pendule simplifié pour motif fractal ---
def double_pendulum(t, y):
    theta1, omega1, theta2, omega2 = y
    delta = theta2 - theta1
    denom = 2 - np.cos(2 * delta)

    dtheta1 = omega1
    dtheta2 = omega2

    domega1 = (np.sin(theta2) * np.cos(delta)
               - np.sin(delta) * (omega2**2 * np.cos(delta) + omega1**2)
               - 2 * np.sin(theta1)) / denom

    domega2 = (2 * np.sin(delta)
               * (omega1**2 + np.cos(theta1) + omega2**2 * np.cos(delta))) / denom

    return [dtheta1, domega1, dtheta2, domega2]

# --- Temps du premier retournement ---
def first_flip_time(theta1_0, theta2_0, max_time=10):
    def flip_event(t, y):
        return abs(y[2]) - np.pi
    flip_event.terminal = True
    flip_event.direction = 0

    try:
        sol = solve_ivp(double_pendulum, [0, max_time],
                        [theta1_0, 0.0, theta2_0, 0.0],
                        events=flip_event, max_step=0.01)
        if sol.t_events[0].size > 0:
            return sol.t_events[0][0]
    except Exception:
        pass
    return np.nan

# --- Grille et calcul ---
N = 400
theta_vals = np.linspace(-np.pi, np.pi, N)
T_map = np.zeros((N, N))

for i, t1 in enumerate(theta_vals):
    for j, t2 in enumerate(theta_vals):
        T_map[i, j] = first_flip_time(t1, t2)

# --- Masquage NaN + style ---
T_map_masked = np.ma.masked_invalid(T_map)
cmap = plt.cm.seismic.copy()
cmap.set_bad(color='white')  # Régions non retournées visibles en blanc

# --- Tracé ---
plt.figure(figsize=(6, 6))
plt.imshow(T_map_masked, origin='lower',
           extent=[-np.pi, np.pi, -np.pi, np.pi],
           cmap=cmap, aspect='auto')
plt.colorbar(label="Temps avant retournement")
plt.xlabel("θ₁ initial")
plt.ylabel("θ₂ initial")
plt.title("Carte fractale du temps de retournement")
plt.tight_layout()
plt.savefig("/mnt/data/fractal_flip_map_white_hole.png", dpi=200)
plt.show()
