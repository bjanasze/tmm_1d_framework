from dataclasses import dataclass
from typing import Tuple
import numpy as np

def eps_to_n(eps: complex) -> complex:
    eps_r = np.real(eps)
    n = np.sqrt((abs(eps) + eps_r) * 0.5)
    k = np.sqrt((abs(eps) - eps_r) * 0.5)
    return n + 1j * np.sign(np.imag(eps)) * k


def n_to_eps(n: complex) -> complex:
    return n**2


def deg2rad(angle: float) -> float:
    return angle * np.pi / 180.0


# ------------------------------------------------
# Anisotropic layer described with diagonal tensors
# ------------------------------------------------

@dataclass
class AnisotropicLayer:
    thickness: float
    eps: np.ndarray # shape (3,)
    mu: np.ndarray = None # shape (3,)

    def __post_init__(self):
        self.eps = np.asarray(self.eps, dtype=complex)

        if self.mu is None:
            self.mu = np.ones(3, dtype=complex)
        else:
            self.mu = np.asarray(self.mu, dtype=complex)

        if self.eps.shape != (3,) or self.mu.shape != (3,):
            raise ValueError("eps and mu must be arrays of shape (3,)")


    @property
    def n(self) -> np.ndarray:
        return np.array([eps_to_n(e) for e in self.eps])
    
    @staticmethod
    def sort_modes(
        values: np.ndarray,
        vectors: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        
        """
        Enforces stable mode ordering:
        [TE+, TM+, TE-, TM-]
        following original implementation.
        """
        order = [0, 2, 1, 3]
        return values[order], vectors[:, order]
    
    def omega_matrix(self, angle: float, mode_sorting: bool = False):
        kx2 = np.sin(deg2rad(angle)) ** 2
        ex, ey, ez = self.eps
        mx, my, mz = self.mu
        
        omega = np.array([[0, 0, 0, my - kx2 / ez],
                          [0, 0, -mx, 0],
                          [0, ey - kx2 / mz, 0, 0],
                          [-ex, 0, 0, 0]])
        
        vals, vecs = np.linalg.eig(omega)

        if mode_sorting:
            vals, vecs = self.sort_modes(vals, vecs)

        return vals, vecs 
    
# ------------------------------------------------
# Isotropic layer 
# ------------------------------------------------

class Layer(AnisotropicLayer):
    def __init__(
        self,
        thickness: float,
        eps: complex,
        mu: complex = 1.0
    ):
        eps_vec = np.array([eps, eps, eps], dtype=complex)
        mu_vec = np.array([mu, mu, mu], dtype=complex)
        super().__init__(thickness, eps_vec, mu_vec)

# ------------------------------------------------
# Semi-infinite medium
# ------------------------------------------------

class Medium(Layer):
    def __init__(self, refractive_index: complex):
        super().__init__(0.0, n_to_eps(refractive_index))