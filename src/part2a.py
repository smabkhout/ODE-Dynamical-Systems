from part1 import step_rk4
from part1 import meth_n_step
import matplotlib.pyplot as plt
import numpy as np
from scipy.signal import find_peaks

# --------- Paramètres des modèles ---------
gamma = 0.5  # taux 
c = 100  # capacité 

# Fonctions différentielles 
def f_malthus(N, t):
    return gamma * N

def f_verhulst(N, t):
    return gamma * N * (1 - N / c)

# Solutions exactes
def sol_malthus_exact(N0, t):
    return N0 * np.exp(gamma * t)

def sol_verhulst_exact(N0, t):
    return (c * N0 * np.exp(gamma * t)) / (c + N0 * (np.exp(gamma * t) - 1))

def lotka_volterra(y, t):
    N, P = y
    dNdt = N * (a - b * P)
    dPdt = P * (c * N - d)
    return np.array([dNdt, dPdt])



if __name__ == "__main__":
    # --------- Simulation pour plusieurs N0 ---------
    t0  = 0
    tf = 20
    N = 200
    h = (tf - t0) / N
    N0_list = [5, 20, 90]  
    plt.figure(figsize=(12, 5))

# Modèle de Malthus 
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

    #  Modèle de Verhulst 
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


#  Période approchée 

    peaks, _ = find_peaks(N_vals)
    if len(peaks) >= 2:
        times_peaks = ts[peaks]
        periods = np.diff(times_peaks)
        estimated_period = np.mean(periods)
        print(f"Période estimée ≈ {estimated_period:.3f}")
    else:
        print("Pas assez de pics détectés pour estimer la période.")

    plt.show()
