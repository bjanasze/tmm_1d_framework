import numpy as np
from typing import List
from .layers import AnisotropicLayer, Medium


def propagation_matrix(layer: AnisotropicLayer, k0: float, angle: float, mode_sorting:bool):
    vals, vecs = layer.omega_matrix(angle, mode_sorting)
    phase = np.exp(vals * k0 * layer.thickness)
    return vecs @ np.diag(phase) @ np.linalg.inv(vecs)

def layer_propagator(layer, k0, angle, mode_sorting=True):
    vals, vecs = layer.omega_matrix(angle, mode_sorting)
    return vals, vecs, vecs @ np.diag(np.exp(vals * k0 * layer.thickness)) @ np.linalg.inv(vecs)

def stack_matrix(layers: List[AnisotropicLayer], k0: float, angle: float, mode_sorting: bool = False):
    M = np.eye(4, dtype=complex)
    for layer in layers:
        M = propagation_matrix(layer, k0, angle,mode_sorting) @ M
    return M


def global_transfer_matrix(
    layers: List[AnisotropicLayer],
    k0: float,
    angle: float,
    input_medium: Medium,
    output_medium: Medium,
    mode_sorting: bool = False
):
    M_in = input_medium.omega_matrix(angle, mode_sorting)[1]
    M_out = output_medium.omega_matrix(angle, mode_sorting)[1]
    return np.linalg.inv(M_out) @ stack_matrix(layers, k0, angle, mode_sorting) @ M_in


def rt_amplitudes(T):
    denom = T[0, 0]*T[2, 2] - T[0, 2]*T[2, 0]
    return dict(
        Rpp=(T[1,0]*T[2,2]-T[1,2]*T[2,0])/denom,
        Rss=(T[0,0]*T[3,2]-T[3,0]*T[0,2])/denom,
        Tpp=T[2,2]/denom,
        Tss=T[0,0]/denom
    )