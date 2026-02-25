"""
Example usage of the TMM framework.

Run:
    python examples.py
"""

import numpy as np

from core.layers import Layer
from core.structure import Structure
from core.analysis import (
    plot_rta_spectrum,
    plot_dispersion_diagram,
    plot_refractive_index_profile,
    plot_field_profile,
    plot_intensity_profile,
    plot_poynting_profile
)


# ---------------------------------------------------------
# Build photonic crystal
# ---------------------------------------------------------

def build_bragg_stack():
    """
    Simple quarter-wave Bragg mirror.
    """

    n1 = 1.45
    n2 = 2.1

    lambda0 = 1.55e-6

    d1 = lambda0 / (4 * n1)
    d2 = lambda0 / (4 * n2)

    A = Layer(d1, n1**2)
    B = Layer(d2, n2**2)

    s = Structure()
    s.add([A, B]).repeat(10)

    return s


def build_cavity():
    """
    Bragg mirror + half-wave cavity + Bragg mirror
    """

    n1 = 1.45
    n2 = 2.1
    nc = 1.0

    lambda0 = 1.55e-6

    d1 = lambda0 / (4 * n1)
    d2 = lambda0 / (4 * n2)
    dc = lambda0 / (2 * nc)

    A = Layer(d1, n1**2)
    B = Layer(d2, n2**2)
    C = Layer(dc, nc**2)

    left = Structure().add([A, B]).repeat(8)
    right = Structure().add([B, A]).repeat(8)

    s = Structure()
    s.add(left.layers)
    s.add(C)
    s.add(right.layers)

    return s


# ---------------------------------------------------------
# Main demo
# ---------------------------------------------------------

def main():

    structure = build_cavity()

    # -------------------------------
    # R/T/A spectrum
    # -------------------------------

    plot_rta_spectrum(
        structure,
        wavelength_range=(1.3e-6, 1.8e-6),
        polarization="TE"
    )

    # -------------------------------
    # Dispersion (unit cell)
    # -------------------------------

    unit_cell = Structure().add(structure.layers[:2])

    plot_dispersion_diagram(
        unit_cell,
        both_polarizations=True
    )

    # -------------------------------
    # Refractive index profile
    # -------------------------------

    plot_refractive_index_profile(
        structure,
        polarization="TE"
    )

    # -------------------------------
    # Field amplitude
    # -------------------------------

    plot_field_profile(
        structure,
        wavelength=1.55e-6,
        polarization="TE"
    )

    # -------------------------------
    # Intensity + index overlay
    # -------------------------------

    plot_intensity_profile(
        structure,
        wavelength=1.55e-6,
        overlay_index=True
    )

    # -------------------------------
    # Poynting vector
    # -------------------------------

    plot_poynting_profile(
        structure,
        wavelength=1.55e-6
    )


# ---------------------------------------------------------
# Entry point
# ---------------------------------------------------------

if __name__ == "__main__":
    main()
