import numpy as np

class CauchyProblem:
   """
    Représente un problème de Cauchy :
        y(t0) = y0
        y'(t) = f(y(t), t)

    Attributs :
        f   : fonction représentant l'équation différentielle, f(y, t)
        y0  : vecteur ou scalaire représentant la condition initiale
        t0  : instant initial
    """
    def __init__(self, y0, t0, f):
        self.y0 = y0      # condition initiale
        self.t0 = t0      # temps initial
        self.f = f        # fonction différentielle
        self.dim = y0.shape[0] if isinstance(y0, np.ndarray) else 1


### Méthodes de résolution ###

def step_euler(y, t, h, f):
    """
    Méthode d'euler
    """
    return y + h * f(y, t)

def step_milieu(y, t, h, f):
    """
    Méthode du point milieu
    """
    k1 = f(y, t)
    k2 = f(y + 0.5 * h * k1, t + 0.5 * h)
    return y + h * k2

 def step_heun(y, t, h, f):
    """
    Méthode de Heun
    """
    k1 = f(y, t)
    k2 = f(y + h * k1, t + h)
    return y + h * 0.5 * (k1 + k2)

def step_rk4(y, t, h, f):
   """
    Méthode de Runge-Kutta d’ordre 4.
    """
    k1 = f(y, t)
    k2 = f(y + 0.5 * h * k1, t + 0.5 * h)
    k3 = f(y + 0.5 * h * k2, t + 0.5 * h)
    k4 = f(y + h * k3, t + h)
    return y + (h / 6) * (k1 + 2*k2 + 2*k3 + k4)


 def meth_n_step(y0, t0, N, h, f, meth):
    """
    Methode calculant un nombre N de pas de taille constante h  
    """
    ys = [y0]
    ts = [t0]
    y = y0
    t = t0
    for _ in range(N):
        y = meth(y, t, h, f)
        t += h
        ys.append(y)
        ts.append(t)
    return np.array(ts), np.array(ys)


def meth_epsilon(y0, t0, tf, eps, f, meth):
    """
    Méthode avec une solution approchée avec un paramétre d'erreur epsilon
    """
    ys = [y0]
    ts = [t0]
    y = y0
    t = t0
    h = (tf - t0) / 10  

    while t < tf:
        if t + h > tf:
            h = tf - t

        y_big = meth(y, t, h, f)
        y_half = meth(y, t, h / 2, f)
        y_small = meth(y_half, t + h / 2, h / 2, f)

        error = np.linalg.norm(y_small - y_big, ord=np.inf)

        if error < eps:
            t += h
            y = y_small
            ts.append(t)
            ys.append(y)
            h *= 1.5  
        else:
            h *= 0.5  

    return np.array(ts), np.array(ys)