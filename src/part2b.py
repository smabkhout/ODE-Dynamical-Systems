#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from scipy.signal import argrelextrema

# -----------------------------------------------------------------------------
# 1. Pendule simple : fréquence vs angle initial
# -----------------------------------------------------------------------------

g = 9.81   # gravité (m/s²)
l = 1.0    # longueur de la tige (m)

def pendulum_eq(t, y):
    """
    Équation du pendule simple :
      y = [θ, ω]
      dθ/dt = ω
      dω/dt = -(g/l) * sin(θ)
    """
    θ, ω = y
    return [ω, -g/l * np.sin(θ)]

def find_frequency(theta0, T_sim=20.0, n_steps=2000):
    """
    Intègre pendulum_eq de t=0 à T_sim, repère les maxima de θ(t),
    calcule la période moyenne T, et renvoie ω = 2π/T.
    """
    sol = solve_ivp(
        pendulum_eq, [0, T_sim], [theta0, 0.0],
        t_eval=np.linspace(0, T_sim, n_steps), rtol=1e-8, atol=1e-10
    )
    θ = sol.y[0]
    t = sol.t
    peaks = argrelextrema(θ, np.greater)[0]
    if len(peaks) < 2:
        return np.nan
    T = np.mean(np.diff(t[peaks]))
    return 2*np.pi / T

def plot_frequency_vs_theta():
    thetas = np.linspace(0.01, np.pi-0.1, 50)
    freqs = [find_frequency(th) for th in thetas]

    plt.figure()
    plt.plot(thetas, freqs, 'o-', label="Mesurée")
    plt.axhline(np.sqrt(g/l), color='r', ls='--', label="Linéaire")
    plt.xlabel("θ₀ (rad)")
    plt.ylabel("Fréquence ω (rad/s)")
    plt.title("Fréquence d'oscillation vs angle initial")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig("pendule_frequence_theta0.png", dpi=200)
    plt.show()

# -----------------------------------------------------------------------------
# 2. Pendule double : trajectoires pour conditions proches
# -----------------------------------------------------------------------------

m = 1.0  # masse identique pour les deux masses

def double_pendulum(t, y):
    """
    Équations du pendule double (symétrisé, masses et longueurs identiques).
    y = [θ₁, ω₁, θ₂, ω₂]
    """
    θ1, ω1, θ2, ω2 = y
    Δ = θ2 - θ1
    denom = 2 - np.cos(2*Δ)

    dθ1 = ω1
    dθ2 = ω2

    dω1 = (
        np.sin(θ2)*np.cos(Δ)
        - np.sin(Δ)*(ω2**2 * np.cos(Δ) + ω1**2)
        - 2*np.sin(θ1)
    ) / denom

    dω2 = (
        2*np.sin(Δ) * (ω1**2 + np.cos(θ1) + ω2**2*np.cos(Δ))
    ) / denom

    return [dθ1, dω1, dθ2, dω2]

def simulate_double_pendulum(theta1_0, theta2_0, T=20.0, n_steps=3000):
    """
    Intègre double_pendulum et trace (x₂(t), y₂(t)) pour l'extrémité.
    """
    y0 = [theta1_0, 0.0, theta2_0, 0.0]
    sol = solve_ivp(
        double_pendulum, [0, T], y0,
        t_eval=np.linspace(0, T, n_steps),
        rtol=1e-8, atol=1e-10
    )

    θ1, θ2 = sol.y[0], sol.y[2]
    x1, y1 = l*np.sin(θ1), -l*np.cos(θ1)
    x2 = x1 + l*np.sin(θ2)
    y2 = y1 - l*np.cos(θ2)

    plt.plot(x2, y2, lw=0.8, label=f"Δθ₂={theta2_0 - np.pi/2:.3f}")

def plot_multiple_trajectories():
    plt.figure(figsize=(8,6))
    base = np.pi/2
    for d in [0.0, 0.001, 0.002, 0.003]:
        simulate_double_pendulum(base, base + d)
    plt.xlabel("x")
    plt.ylabel("y")
    plt.axis("equal")
    plt.title("Trajectoires du pendule double\nconditions initiales proches")
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig("trajectoires_double_pendule.png", dpi=200)
    plt.show()

# -----------------------------------------------------------------------------
# 3. Carte fractale du temps de premier retournement
# -----------------------------------------------------------------------------

def first_flip_time(theta1_0, theta2_0, max_time=10.0):
    """
    Renvoie t tel que |θ₂(t)| atteint π pour la première fois,
    ou NaN si pas de retournement dans [0, max_time].
    """
    def event(t, y):
        return abs(y[2]) - np.pi
    event.terminal = True
    event.direction = 0

    sol = solve_ivp(
        double_pendulum, [0, max_time],
        [theta1_0, 0.0, theta2_0, 0.0],
        events=event,
        max_step=0.05,
        rtol=1e-6, atol=1e-8
    )
    return sol.t_events[0][0] if sol.t_events[0].size > 0 else np.nan

def plot_flip_time_map(N=200, max_time=10.0):
    thetas = np.linspace(-np.pi, np.pi, N)
    T_map = np.empty((N, N))
    for i, t1 in enumerate(thetas):
        for j, t2 in enumerate(thetas):
            T_map[i, j] = first_flip_time(t1, t2, max_time)

    # Masque les NaN pour avoir une zone blanche
    T_mask = np.ma.masked_invalid(T_map)

    cmap = plt.cm.RdYlGn.reversed()
    cmap.set_bad(color='white')

    plt.figure(figsize=(6,6))
    plt.imshow(
        T_mask, origin='lower',
        extent=[-np.pi, np.pi, -np.pi, np.pi],
        cmap=cmap, aspect='auto', vmin=0, vmax=max_time
    )
    plt.colorbar(label="Temps avant retournement (s)")
    plt.xlabel("θ₁ initial")
    plt.ylabel("θ₂ initial")
    plt.title("Carte fractale du temps de retournement")
    plt.tight_layout()
    plt.savefig("flip_time_map_fractal.png", dpi=200)
    plt.show()

# -----------------------------------------------------------------------------
# Entrée principale
# -----------------------------------------------------------------------------

def main():
    plot_frequency_vs_theta()
    plot_multiple_trajectories()
    print("Génération de la carte fractale du temps de retournement…")
    plot_flip_time_map(N=150, max_time=8.0)

if __name__ == "__main__":
    main()
