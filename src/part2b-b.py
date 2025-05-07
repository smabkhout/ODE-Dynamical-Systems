import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
from scipy.integrate import solve_ivp

# --- Paramètres physiques ---
g = 9.81  # gravité
l = 1.0   # longueur des tiges
m = 1.0   # masse

# --- Équations différentielles du pendule double ---
def double_pendulum(t, y):
    θ1, ω1, θ2, ω2 = y
    Δ = θ2 - θ1
    denom = (2 * m - m * np.cos(2 * Δ))

    dθ1 = ω1
    dθ2 = ω2

    dω1 = (m * g * np.sin(θ2) * np.cos(Δ) -
           m * np.sin(Δ) * (l * ω2**2 * np.cos(Δ) + l * ω1**2) -
           (2 * m) * g * np.sin(θ1)) / (l * denom)

    dω2 = ((2 * np.sin(Δ)) *
           (ω1**2 * l * m + g * m * np.cos(θ1) +
            ω2**2 * l * m * np.cos(Δ))) / (l * denom)

    return [dθ1, dω1, dθ2, dω2]

# --- Conditions initiales ---
θ1_0 = np.pi / 2
θ2_0 = np.pi / 2 + 0.01
y0 = [θ1_0, 0.0, θ2_0, 0.0]

# --- Temps de simulation ---
T = 20
dt = 0.02
t_eval = np.arange(0, T, dt)

# --- Intégration numérique ---
sol = solve_ivp(double_pendulum, [0, T], y0, t_eval=t_eval)
θ1, θ2 = sol.y[0], sol.y[2]

# --- Calcul des coordonnées (x, y) ---
x1 = l * np.sin(θ1)
y1 = -l * np.cos(θ1)
x2 = x1 + l * np.sin(θ2)
y2 = y1 - l * np.cos(θ2)

# --- Préparation de l’animation ---
fig, ax = plt.subplots()
ax.set_xlim(-2.2, 2.2)
ax.set_ylim(-2.2, 2.2)
ax.set_aspect('equal')
ax.grid()
ax.set_title("Pendule double (animation)")

# Ligne reliant les points (pivot -> masse1 -> masse2)
line, = ax.plot([], [], 'o-', lw=2, color='gray')
# Masses (en bleu)
mass1, = ax.plot([], [], 'bo', markersize=12)
mass2, = ax.plot([], [], 'bo', markersize=12)

def init():
    line.set_data([], [])
    mass1.set_data([], [])
    mass2.set_data([], [])
    return line, mass1, mass2

def update(i):
    thisx = [0, x1[i], x2[i]]
    thisy = [0, y1[i], y2[i]]
    line.set_data(thisx, thisy)
    mass1.set_data([thisx[1]], [thisy[1]])  # Important : utiliser des listes
    mass2.set_data([thisx[2]], [thisy[2]])
    return line, mass1, mass2

ani = animation.FuncAnimation(fig, update, frames=len(t_eval),
                              init_func=init, blit=True, interval=dt*1000)
plt.savefig("double_pendule_animation.png")
plt.show()
