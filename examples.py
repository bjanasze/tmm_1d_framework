import numpy as np

from layers import Layer, AnisotropicLayer
from structure import Structure
from analysis import (
    plot_rta_spectrum,
    plot_dispersion_diagram,
    plot_field_profile,
    plot_intensity_profile,
    plot_poynting_profile,
    plot_refractive_index_profile,
)


# -------------------------------------------------
# Example 1 — Simple Bragg mirror
# -------------------------------------------------

def example_bragg_mirror():
    print("Running Bragg mirror example...")

    n1 = 1.45
    n2 = 2.1
    d1 = 200e-9
    d2 = 150e-9

    s = Structure()
    s.add([
        Layer(d1, n1**2),
        Layer(d2, n2**2),
    ]).repeat(10)

    plot_rta_spectrum(
        s,
        wavelength_range=(0.8e-6, 1.6e-6),
        polarization="TE",
    )


# -------------------------------------------------
# Example 2 — Dispersion of unit cell
# -------------------------------------------------

def example_dispersion():
    print("Running dispersion example...")

    n1 = 1.5
    n2 = 3.0
    d1 = 200e-9
    d2 = 200e-9

    unit_cell = Structure()
    unit_cell.add([
        Layer(d1, n1**2),
        Layer(d2, n2**2),
    ])

    L = d1 + d2

    k0_min = 0.5 * np.pi / L
    k0_max = 3.0 * np.pi / L

    plot_dispersion_diagram(
        unit_cell,
        k0_range=(k0_min, k0_max),
        both_polarizations=True
    )


# -------------------------------------------------
# Example 3 — Field & intensity profile
# -------------------------------------------------

def example_field_profile():
    print("Running field profile example...")

    s = Structure()
    s.add([
        Layer(200e-9, 1.45**2),
        Layer(150e-9, 2.1**2),
    ]).repeat(8)

    wavelength = 1.55e-6

    plot_field_profile(
        s,
        wavelength,
        polarization="TE"
    )

    plot_intensity_profile(
        s,
        wavelength,
        polarization="TE",
        overlay_index=True
    )


# -------------------------------------------------
# Example 4 — Poynting vector
# -------------------------------------------------

def example_poynting():
    print("Running Poynting vector example...")

    s = Structure()
    s.add([
        Layer(200e-9, 1.5**2),
        Layer(200e-9, 2.5**2),
    ]).repeat(6)

    wavelength = 1.2e-6

    plot_poynting_profile(
        s,
        wavelength,
        polarization="TM"
    )


# -------------------------------------------------
# Example 5 — Anisotropic layer
# -------------------------------------------------

def example_anisotropic():
    print("Running anisotropic layer example...")

    s = Structure()
    s.add([
        Layer(200e-9, 2.0**2),
        AnisotropicLayer(
            150e-9,
            eps=[2.2**2, 2.5**2, 3.0**2]
        ),
    ]).repeat(5)

    wavelength = 1.55e-6

    plot_refractive_index_profile(
        s,
        polarization="TM",
        angle=30
    )


# -------------------------------------------------
# Run selected examples
# -------------------------------------------------

if __name__ == "__main__":

    example_bragg_mirror()
    example_dispersion()
    example_field_profile()
    example_poynting()
    example_anisotropic()