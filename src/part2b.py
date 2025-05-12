# Reimporting after kernel reset
import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.signal import argrelextrema

# --- Constantes physiques ---
g = 9.81  # gravité
l = 1.0   # longueur des tiges
m = 1.0   # masse des pendules

# --- Équation différentielle du pendule simple ---
def pendulum_eq(t, y):
    """
    y = [theta, omega]
    """
    theta, omega = y
    return [omega, -g / l * np.sin(theta)]

def find_frequency(theta0):
    """
    Fréquence d’oscillation pour angle initial theta0.
    """
    sol = solve_ivp(pendulum_eq, [0, 20], [theta0, 0],
                    t_eval=np.linspace(0, 20, 2000))
    theta = sol.y[0]
    t = sol.t
    max_idx = argrelextrema(theta, np.greater)[0]
    if len(max_idx) < 2:
        return np.nan
    T = np.mean(np.diff(t[max_idx]))
    return 2 * np.pi / T

def plot_frequency_vs_theta():
    """
    Trace la fréquence mesurée en fonction de l’angle initial.
    """
    theta_vals = np.linspace(0.01, np.pi - 0.1, 50)
    freqs = [find_frequency(th) for th in theta_vals]
    plt.figure()
    plt.plot(theta_vals, freqs, label="Mesurée")
    plt.axhline(np.sqrt(g / l), color='r', linestyle='--', label="Linéraire")
    plt.xlabel("θ₀ (rad)")
    plt.ylabel("Fréquence (rad/s)")
    plt.title("Fréquence vs angle initial")
    plt.legend()
    plt.grid()
    plt.savefig("pendule_frequence_theta0.png")
    plt.show()

# --- Équation du pendule double ---
def double_pendulum(t, y):
    """
    y = [theta1, omega1, theta2, omega2]
    """
    theta1, omega1, theta2, omega2 = y
    delta = theta2 - theta1
    denom = 2*m - m*np.cos(2*delta)

    dtheta1 = omega1
    dtheta2 = omega2

    domega1 = (m*g*np.sin(theta2)*np.cos(delta)
               - m*np.sin(delta)*(l*omega2**2*np.cos(delta) + l*omega1**2)
               - 2*m*g*np.sin(theta1)) / (l*denom)

    domega2 = (2*np.sin(delta)
               *(omega1**2*l*m + g*m*np.cos(theta1)
                 + omega2**2*l*m*np.cos(delta))) / (l*denom)

    return [dtheta1, domega1, dtheta2, domega2]

def simulate_double_pendulum(theta1_0, theta2_0, T=20):
    """
    Génère et trace la trajectoire x2,y2 de l’extrémité.
    """
    y0 = [theta1_0, 0, theta2_0, 0]
    sol = solve_ivp(double_pendulum, [0, T], y0, t_eval=np.linspace(0, T, 3000))
    theta1, theta2 = sol.y[0], sol.y[2]
    x1, y1 = l*np.sin(theta1), -l*np.cos(theta1)
    x2, y2 = x1 + l*np.sin(theta2), y1 - l*np.cos(theta2)
    plt.plot(x2, y2, lw=0.5, label=f"θ₂₀={theta2_0:.3f}")
    plt.xlabel("x"); plt.ylabel("y"); plt.axis("equal"); plt.grid()

def plot_multiple_trajectories():
    """
    Trace plusieurs trajectoires pour conditions initiales proches.
    """
    plt.figure(figsize=(8,6))
    for d in [0, 0.001, 0.002, 0.003]:
        simulate_double_pendulum(np.pi/2, np.pi/2 + d)
    plt.title("Trajectoires pour conditions initiales proches")
    plt.legend()
    plt.savefig("trajectories.png")
    plt.show()

# --- Question 4 : Temps de premier retournement ---
def first_flip_time(theta1_0, theta2_0, max_time=20):
    """
    Temps où |theta2| atteint pi pour la première fois.
    """
    y0 = [theta1_0, 0.0, theta2_0, 0.0]
    def flip_event(t, y):
        return abs(y[2]) - np.pi
    flip_event.terminal = True
    flip_event.direction = 0

    sol = solve_ivp(double_pendulum, [0, max_time], y0,
                    events=flip_event, max_step=0.01)
    if sol.t_events[0].size > 0:
        return sol.t_events[0][0]
    return np.nan

def plot_flip_time_map():
    """
    Trace la carte du temps de premier retournement.
    """
    theta_range = np.linspace(np.pi/2 - 0.1, np.pi/2 + 0.1, 100)
    T_map = np.zeros((len(theta_range), len(theta_range)))
    for i, t1 in enumerate(theta_range):
        for j, t2 in enumerate(theta_range):
            T_map[i,j] = first_flip_time(t1, t2)
    plt.figure(figsize=(8,6))
    plt.imshow(T_map, extent=[theta_range[0],theta_range[-1],
                              theta_range[0],theta_range[-1]],
               origin='lower', cmap='inferno', aspect='auto')
    plt.colorbar(label="Temps de retournement (s)")
    plt.xlabel("θ₁ initial"); plt.ylabel("θ₂ initial")
    plt.title("Carte du temps de premier retournement")
    plt.savefig("flip_time_map.png")
    plt.show()

# --- Point d’entrée ---
def main():
    plot_frequency_vs_theta()
    plot_multiple_trajectories()
    print("Affichage de la carte du temps de retournement…")
    plot_flip_time_map()

if __name__ == "__main__":
    main()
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
