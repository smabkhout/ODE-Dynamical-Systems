import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt

g = 9.81
l = 1.0

def pendulum_eq(t, y):
    theta, omega = y
    return [omega, -g / l * np.sin(theta)]

def find_frequency(theta0):
    sol = solve_ivp(pendulum_eq, [0, 20], [theta0, 0], t_eval=np.linspace(0, 20, 2000))
    theta = sol.y[0]
    t = sol.t
    # Détection des maxima (passages à vitesse nulle)
    from scipy.signal import argrelextrema
    max_indices = argrelextrema(theta, np.greater)[0]
    if len(max_indices) < 2:
        return np.nan
    T = np.mean(np.diff(t[max_indices]))
    return 2 * np.pi / T

theta_vals = np.linspace(0.01, np.pi - 0.1, 50)
frequencies = [find_frequency(theta) for theta in theta_vals]

plt.plot(theta_vals, frequencies, label="Fréquence mesurée")
plt.axhline(np.sqrt(g / l), color='r', linestyle='--', label="Petites oscillations")
plt.xlabel("θ₀ (rad)")
plt.ylabel("Fréquence (rad/s)")
plt.legend()
plt.title("Fréquence du pendule en fonction de l’angle initial")
plt.grid()
plt.savefig("pendule_frequence_theta0.png")
plt.show()

def double_pendulum(t, y, m=1, l=1):
    θ1, ω1, θ2, ω2 = y
    Δ = θ2 - θ1
    den1 = (2*m - m*np.cos(2*Δ))

    dθ1 = ω1
    dθ2 = ω2

    dω1 = (m * g * np.sin(θ2) * np.cos(Δ) -
           m * np.sin(Δ) * (l * ω2**2 * np.cos(Δ) + l * ω1**2) -
           (2*m) * g * np.sin(θ1)) / (l * den1)

    dω2 = ((2*np.sin(Δ)) *
           (ω1**2 * l * m + g * m * np.cos(θ1) +
            ω2**2 * l * m * np.cos(Δ))) / (l * den1)

    return [dθ1, dω1, dθ2, dω2]
def simulate_double_pendulum(theta1_0, theta2_0, T=20):
    y0 = [theta1_0, 0, theta2_0, 0]
    sol = solve_ivp(lambda t, y: double_pendulum(t, y), [0, T], y0, t_eval=np.linspace(0, T, 3000))
    θ1, θ2 = sol.y[0], sol.y[2]
    x1 = l * np.sin(θ1)
    y1 = -l * np.cos(θ1)
    x2 = x1 + l * np.sin(θ2)
    y2 = y1 - l * np.cos(θ2)

    plt.plot(x2, y2, lw=0.5)
    plt.xlabel("x")
    plt.ylabel("y")
    plt.title("Trajectoire de l’extrémité du pendule double")
    plt.axis("equal")
    plt.grid()
    plt.show()

simulate_double_pendulum(np.pi/2, np.pi/2.01)

for delta in [0, 0.001, 0.002, 0.003]:
    simulate_double_pendulum(np.pi/2, np.pi/2 + delta)
def first_flip_time(theta1_0, theta2_0, max_time=20):
    y0 = [theta1_0, 0, theta2_0, 0]
    sol = solve_ivp(lambda t, y: double_pendulum(t, y), [0, max_time], y0,
                    t_eval=np.linspace(0, max_time, 2000))
    for i, theta2 in enumerate(sol.y[2]):
        if abs(theta2) > np.pi:
            return sol.t[i]
    return np.nan  # Pas de retournement

theta_range = np.linspace(np.pi/2 - 0.1, np.pi/2 + 0.1, 100)
T_map = np.zeros((len(theta_range), len(theta_range)))

for i, t1 in enumerate(theta_range):
    for j, t2 in enumerate(theta_range):
        T_map[i, j] = first_flip_time(t1, t2)

plt.imshow(T_map, extent=[theta_range[0], theta_range[-1], theta_range[0], theta_range[-1]],
           origin='lower', cmap='inferno', aspect='auto')
plt.colorbar(label="Temps du premier retournement (s)")
plt.xlabel("θ1 initial")
plt.ylabel("θ2 initial")
plt.title("Carte du temps de retournement")
plt.show()


