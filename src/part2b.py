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
    Équation différentielle du pendule simple :
        y = [theta, omega]
    """
    theta, omega = y
    return [omega, -g / l * np.sin(theta)]

def find_frequency(theta0):
    """
    Calcule la fréquence d’oscillation pour une condition initiale theta0
    en détectant deux maxima successifs de theta(t).
    """
    sol = solve_ivp(pendulum_eq, [0, 20], [theta0, 0], t_eval=np.linspace(0, 20, 2000))
    theta = sol.y[0]
    t = sol.t
    max_indices = argrelextrema(theta, np.greater)[0]
    if len(max_indices) < 2:
        return np.nan
    T = np.mean(np.diff(t[max_indices]))
    return 2 * np.pi / T

def plot_frequency_vs_theta():
    """
    Trace la fréquence mesurée du pendule simple en fonction de l’angle initial.
    """
    theta_vals = np.linspace(0.01, np.pi - 0.1, 50)
    frequencies = [find_frequency(theta) for theta in theta_vals]

    plt.figure()
    plt.plot(theta_vals, frequencies, label="Fréquence mesurée")
    plt.axhline(np.sqrt(g / l), color='r', linestyle='--', label="Petites oscillations")
    plt.xlabel("θ₀ (rad)")
    plt.ylabel("Fréquence (rad/s)")
    plt.legend()
    plt.title("Fréquence du pendule simple en fonction de l’angle initial")
    plt.grid()
    plt.savefig("pendule_frequence_theta0.png")
    plt.show()

# --- Équation différentielle du pendule double ---
def double_pendulum(t, y):
    """
    Équation différentielle du pendule double :
        y = [theta1, omega1, theta2, omega2]
    """
    theta1, omega1, theta2, omega2 = y
    delta = theta2 - theta1
    denom = (2 * m - m * np.cos(2 * delta))

    dtheta1 = omega1
    dtheta2 = omega2

    domega1 = (m * g * np.sin(theta2) * np.cos(delta)
               - m * np.sin(delta) * (l * omega2**2 * np.cos(delta) + l * omega1**2)
               - 2 * m * g * np.sin(theta1)) / (l * denom)

    domega2 = (2 * np.sin(delta)
               * (omega1**2 * l * m + g * m * np.cos(theta1) + omega2**2 * l * m * np.cos(delta))) / (l * denom)

    return [dtheta1, domega1, dtheta2, domega2]

def simulate_double_pendulum(theta1_0, theta2_0, T=20):
    """
    Simule le mouvement du pendule double et trace la trajectoire de l’extrémité.
    """
    y0 = [theta1_0, 0, theta2_0, 0]
    sol = solve_ivp(double_pendulum, [0, T], y0, t_eval=np.linspace(0, T, 3000))
    theta1, theta2 = sol.y[0], sol.y[2]

    x1 = l * np.sin(theta1)
    y1 = -l * np.cos(theta1)
    x2 = x1 + l * np.sin(theta2)
    y2 = y1 - l * np.cos(theta2)

    plt.plot(x2, y2, lw=0.5)
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title(f"Trajectoire pour θ2(0) = {theta2_0:.3f}")
    plt.axis("equal")
    plt.grid()

def plot_multiple_trajectories():
    """
    Affiche plusieurs trajectoires avec des conditions initiales proches.
    """
    plt.figure(figsize=(8, 6))
    for delta in [0, 0.001, 0.002, 0.003]:
        simulate_double_pendulum(np.pi / 2, np.pi / 2 + delta)
    plt.legend([f"θ2_0 = π/2 + {d}" for d in [0, 0.001, 0.002, 0.003]])
    plt.savefig("trajectoires_proches_pendule_double.png")
    plt.show()

def first_flip_time(theta1_0, theta2_0, max_time=20):
    """
    Retourne le temps du premier retournement (|θ2| > π).
    """
    y0 = [theta1_0, 0, theta2_0, 0]
    sol = solve_ivp(double_pendulum, [0, max_time], y0, t_eval=np.linspace(0, max_time, 2000))
    for i, theta2 in enumerate(sol.y[2]):
        if abs(theta2) > np.pi:
            return sol.t[i]
    return np.nan

def plot_flip_time_map():
    """
    Génère une carte du temps de retournement pour différents couples (θ1_0, θ2_0).
    """
    theta_range = np.linspace(np.pi/2 - 0.1, np.pi/2 + 0.1, 100)
    T_map = np.zeros((len(theta_range), len(theta_range)))

    for i, t1 in enumerate(theta_range):
        for j, t2 in enumerate(theta_range):
            T_map[i, j] = first_flip_time(t1, t2)

    plt.figure(figsize=(8, 6))
    plt.imshow(T_map, extent=[theta_range[0], theta_range[-1], theta_range[0], theta_range[-1]],
               origin='lower', cmap='inferno', aspect='auto')
    plt.colorbar(label="Temps du premier retournement (s)")
    plt.xlabel("θ1 initial")
    plt.ylabel("θ2 initial")
    plt.title("Carte du temps de retournement du pendule double")
    plt.savefig("carte_temps_retournement.png")
    plt.show()

# --- Point d’entrée ---
def main():
    print("Analyse du pendule simple : fréquence vs angle initial")
    plot_frequency_vs_theta()
    
    print("\nTrajectoires du pendule double pour conditions initiales proches")
    plot_multiple_trajectories()
    
    print("\nCarte du temps de retournement du pendule double")
    plot_flip_time_map()

if __name__ == "__main__":
    main()
