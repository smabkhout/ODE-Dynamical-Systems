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

