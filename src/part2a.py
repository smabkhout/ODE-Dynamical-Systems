from part1 import step_rk4
from part1 import meth_n_step
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks

# --------- Paramètres des modèles ---------
gamma = 0.5  # taux de croissance
kappa = 100  # capacité limite

# --------- Fonctions différentielles ---------
def f_malthus(N, t):
    return gamma * N

def f_verhulst(N, t):
    return gamma * N * (1 - N / kappa)

# --------- Solutions exactes ---------
def sol_malthus_exact(N0, t):
    return N0 * np.exp(gamma * t)

def sol_verhulst_exact(N0, t):
    return (kappa * N0 * np.exp(gamma * t)) / (kappa + N0 * (np.exp(gamma * t) - 1))

def lotka_volterra(y, t):
    N, P = y
    dNdt = N * (a - b * P)
    dPdt = P * (c * N - d)
    return np.array([dNdt, dPdt])

def plot_nearby_solutions(f, y0, t0, tf, N, h, step, delta=0.5, k=12, density=20):
    plt.figure()

    # Tracé du champ des tangentes dans un carré centré en y0
    x_vals = np.linspace(y0[0] - delta, y0[0] + delta, density)
    y_vals = np.linspace(y0[1] - delta, y0[1] + delta, density)
    X, Y = np.meshgrid(x_vals, y_vals)
    U = np.zeros_like(X)
    V = np.zeros_like(Y)

    for i in range(X.shape[0]):
        for j in range(X.shape[1]):
            point = np.array([X[i, j], Y[i, j]])
            vec = f(point, 0)
            U[i, j], V[i, j] = vec[0], vec[1]

    plt.quiver(X, Y, U, V, angles='xy', scale_units='xy', scale=1.5, alpha=0.3, color='gray')

    # Solution principale
    ts_main, ys_main = meth_n_step(y0, t0, N, h, f, step)
    plt.plot(ys_main[:, 0], ys_main[:, 1], label="y₀", color="black", linewidth=2)

    # Solutions perturbées
    for i in range(k):
        angle = 2 * np.pi * i / k
        perturbation = delta * np.array([np.cos(angle), np.sin(angle)])
        y0_perturbed = y0 + perturbation
        ts, ys = meth_n_step(y0_perturbed, t0, N, h, f, step)
        plt.plot(ys[:, 0], ys[:, 1], linestyle="dotted")

    plt.title("Trajectoires locales autour de y₀ (champ + solutions)")
    plt.xlabel("y₁ (ex : proies)")
    plt.ylabel("y₂ (ex : prédateurs)")
    plt.grid()
    plt.axis("equal")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    # --------- Simulation pour plusieurs N0 ---------
    t0  = 0
    tf = 20
    N = 200
    h = (tf - t0) / N
    N0_list = [5, 20, 90]  # populations initiales crédibles

    plt.figure(figsize=(12, 5))

# --- Modèle de Malthus ---
    plt.subplot(1, 2, 1)
    t_vals = np.linspace(t0, tf, N+1)
    for N0 in N0_list:
        ts, Ns = meth_n_step(np.array([N0]), t0, N, h, f_malthus, step_rk4)
        plt.plot(ts, Ns[:, 0], label=f"N₀ = {N0} (num)")
        plt.plot(t_vals, sol_malthus_exact(N0, t_vals), '--', label=f"N₀ = {N0} (exacte)")

    plt.title("Modèle de Malthus (croissance exponentielle)")
    plt.xlabel("Temps")
    plt.ylabel("Population N(t)")
    plt.grid()
    plt.legend()

    # --- Modèle de Verhulst ---
    plt.subplot(1, 2, 2)
    for N0 in N0_list:
        ts, Ns = meth_n_step(np.array([N0]), t0, N, h, f_verhulst, step_rk4)
        plt.plot(ts, Ns[:, 0], label=f"N₀ = {N0} (num)")
        plt.plot(t_vals, sol_verhulst_exact(N0, t_vals), '--', label=f"N₀ = {N0} (exacte)")

    plt.title("Modèle de Verhulst (croissance logistique)")
    plt.xlabel("Temps")
    plt.ylabel("Population N(t)")
    plt.grid()
    plt.legend()

    plt.tight_layout()
    plt.show()


    a = 1.2
    b = 0.6
    c = 0.8 
    d = 0.3



    y0 = np.array([10.0, 5.0])  # N(0), P(0)
    t0 = 0
    tf = 100
    N_steps = 1000
    h = (tf - t0) / N_steps

    ts, ys = meth_n_step(y0, t0, N_steps, h, lotka_volterra, step_rk4)
    N_vals = ys[:, 0]
    P_vals = ys[:, 1]

# --------- Tracé de N(t) et P(t) ---------
    plt.figure()
    plt.plot(ts, N_vals, label="Proies N(t)")
    plt.plot(ts, P_vals, label="Prédateurs P(t)")
    plt.xlabel("Temps")
    plt.ylabel("Population")
    plt.title("Évolution temporelle des populations (Lotka-Volterra)")
    plt.grid()
    plt.legend()


# --------- Période approchée ---------
# Méthode : détection des pics de N(t)
    peaks, _ = find_peaks(N_vals)
    if len(peaks) >= 2:
        times_peaks = ts[peaks]
        periods = np.diff(times_peaks)
        estimated_period = np.mean(periods)
        print(f"Période estimée ≈ {estimated_period:.3f}")
    else:
        print("Pas assez de pics détectés pour estimer la période.")

    plt.show()

    y0 = np.array([10.0, 5.0])
    t0 = 0
    tf = 50
    N_steps = 1000
    h = (tf - t0) / N_steps

    plot_nearby_solutions(lotka_volterra, y0, t0, tf, N_steps, h, step_rk4, delta=0.5, k=16, density=10)
