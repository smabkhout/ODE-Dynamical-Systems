import numpy as np

class CauchyProblem:
    """
    Représente un problème de Cauchy :
        y'(t) = f(y(t), t), avec y(t0) = y0
    """
    def __init__(self, y0, t0, f):
        self.y0 = y0      # condition initiale
        self.t0 = t0      # temps initial
        self.f = f        # fonction différentielle
