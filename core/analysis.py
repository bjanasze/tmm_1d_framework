import numpy as np
from .engine import global_transfer_matrix, rt_amplitudes, stack_matrix, layer_propagator
from .layers import Medium, AnisotropicLayer, eps_to_n
from typing import Tuple
from .structure import Structure

# physical observables/variables 

def reflection_transmission(
    structure,
    wavelength,
    angle=0,
    n_in=1,
    n_out=1
):
    k0 = 2*np.pi / wavelength

    T = global_transfer_matrix(
        structure.layers,
        k0,
        angle,
        Medium(n_in),
        Medium(n_out)
    )
    return rt_amplitudes(T)

def bloch_k(
    unit_cell,
    wavelength: float,
    angle: float = 0.0,
    polarization: str = "TE"
) -> complex:
    """
    Computes Bloch wavevector for a single wavelength.
    """

    k0 = 2 * np.pi / wavelength 
    L = np.sum(layer.thickness for layer in unit_cell)

    # M = stack_matrix(unit_cell.layers, k0, angle, mode_sorting=True)
    M = global_transfer_matrix(
        unit_cell.layers,
        k0,
        angle,
        Medium(1),
        Medium(1),
        mode_sorting=True
    )
    pol = polarization.upper()

    if pol == "TE":
        trace = 0.5 * (M[1, 1] + M[3, 3])
    elif pol == "TM":
        trace = 0.5 * (M[0, 0] + M[2, 2])
    else:
        raise ValueError("polarization must be TE or TM")

    return np.arccos(trace) / L

def dispersion_relation(
    unit_cell,
    wavelengths: np.ndarray,
    angle: float = 0.0,
    polarization: str = "TE"
) -> np.ndarray:
    return np.array([
        bloch_k(unit_cell, wl, angle, polarization)
        for wl in wavelengths
    ])

def refractive_index_profile(
    structure: Structure,
    polarization: str = "TE",
    angle: float = 0.0,
    resolution: int = 10
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Returns spatial coordinate and refractive index profile.

    Parameters
    ----------
    structure : Structure
    polarization : 'TE', 'TM', or 'avg'
    angle : incidence angle in degrees
    resolution : number of samples per layer

    Returns
    -------
    x : ndarray
    n : ndarray
    """

    x_vals = []
    n_vals = []

    x_pos = 0.0
    theta = np.deg2rad(angle)

    for layer in structure:

        ex,ey,ez = layer.eps  # [eps_x, eps_y, eps_z]

        if polarization.upper() == "TE":
            n_layer = eps_to_n(ey)

        elif polarization.upper() == "TM":
            n_layer = np.sqrt(
                (np.cos(theta) ** 2) * eps_to_n(ex) ** 2 +
                (np.sin(theta) ** 2) * eps_to_n(ez) ** 2
            )

        else:  # average
            n_layer = np.mean([eps_to_n(ex),
                               np.sqrt(
                                   (np.cos(theta) ** 2) * eps_to_n(ex) ** 2 +
                                   (np.sin(theta) ** 2) * eps_to_n(ez) ** 2
                                   )])

        xs = np.linspace(
            x_pos,
            x_pos + layer.thickness,
            resolution,
            endpoint=False
        )

        ns = np.full(xs.shape, n_layer, dtype=complex)

        x_vals.append(xs)
        n_vals.append(ns)

        x_pos += layer.thickness

    return np.concatenate(x_vals), np.concatenate(n_vals)




def rta_spectrum(
    structure,
    wavelengths: np.ndarray,
    angle: float = 0.0,
    polarization: str = "TE",
    n_in: float = 1.0,
    n_out: float = 1.0
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Computes Reflectance, Transmittance, Absorbance spectra.

    Returns
    -------
    R, T, A : ndarrays
    """

    R = np.zeros_like(wavelengths, dtype=float)
    T = np.zeros_like(wavelengths, dtype=float)

    pol = polarization.upper()

    for i, wl in enumerate(wavelengths):
        k0 = 2 * np.pi / wl

        Tmat = global_transfer_matrix(
            structure.layers,
            k0,
            angle,
            Medium(n_in),
            Medium(n_out)
        )

        rt = rt_amplitudes(Tmat)

        if pol == "TE":
            r = rt["Rss"]
            t = rt["Tss"]
        else:
            r = rt["Rpp"]
            t = rt["Tpp"]

        R[i] = np.abs(r)**2
        T[i] = np.abs(t)**2

    A = 1.0 - R - T
    return R, T, A


def select_forward_mode(values, vectors, polarization="TE"):
    """
    Select forward-propagating eigenmode with desired polarization.

    Parameters
    ----------
    values : ndarray (4,)
        Eigenvalues
    vectors : ndarray (4,4)
        Eigenvectors (columns)
    polarization : 'TE' or 'TM'

    Returns
    -------
    field_vector : ndarray (4,)
    """

    pol = polarization.upper()

    # Forward modes: positive real eigenvalue
    forward_idx = np.where(np.real(values) > 0)[0]

    if len(forward_idx) == 0:
        raise RuntimeError("No forward propagating mode found")

    best_score = -np.inf
    best_vec = None

    for i in forward_idx:
        v = vectors[:, i]

        Ex, Ey, Hx, Hy = v

        if pol == "TE":
            score = abs(Ey)**2 + abs(Hx)**2
        elif pol == "TM":
            score = abs(Ex)**2 + abs(Hy)**2
        else:
            raise ValueError("polarization must be TE or TM")

        if score > best_score:
            best_score = score
            best_vec = v

    if best_vec is None:
        raise RuntimeError("Failed to select polarization mode")

    return best_vec


def compute_layer_fields(
    structure,
    wavelength,
    angle=0.0,
    n_in=1.0,
    polarization= "TE"
):
    """
    Returns list of field vectors at each interface.
    """

    k0 = 2 * np.pi / wavelength
    fields = []

    # input medium eigenvectors
    medium = Medium(n_in)
    vals_in, Vin = medium.omega_matrix(angle, mode_sorting=True)
    # excite forward TE mode by default
    f = select_forward_mode(vals_in, Vin, polarization)

    fields.append(f)

    for layer in structure:
        vals, vecs = layer.omega_matrix(angle, mode_sorting=True)
        P = vecs @ np.diag(np.exp(vals * k0 * layer.thickness)) @ np.linalg.inv(vecs)
        f = P @ f
        fields.append(f)

    return fields

def field_profile(
    structure,
    wavelength,
    angle=0.0,
    n_in = 1.0,
    polarization="TE",
    samples_per_layer=100
):
    """
    Returns spatial coordinate and |E| field magnitude.
    """

    k0 = 2 * np.pi / wavelength
    fields = compute_layer_fields(structure, wavelength, angle, n_in, polarization)

    xs = []
    Es = []

    pos = 0.0

    for i, layer in enumerate(structure):

        vals, vecs = layer.omega_matrix(angle, mode_sorting=True)
        invV = np.linalg.inv(vecs)
        a0 = fields[i]

        z = np.linspace(0, layer.thickness, samples_per_layer)

        for zi in z:
            phase = np.exp(vals * k0 * zi)
            fz = vecs @ (phase * (invV @ a0))

            if polarization.upper() == "TE":
                E = fz[1]
            else:
                E = fz[0]

            xs.append(pos + zi)
            Es.append(np.abs(E))

        pos += layer.thickness

    return np.array(xs), np.array(Es)


def poynting_profile(
    structure,
    wavelength,
    angle=0.0,
    polarization="TE",
    samples_per_layer=100,
    n_in=1.0
):
    """
    Returns position array and longitudinal Poynting vector S_z(x).
    """

    k0 = 2 * np.pi / wavelength
    pol = polarization.upper()

    xs = []
    Sz = []

    # --- input medium: select correct forward mode ---
    medium = Medium(n_in)
    vals_in, Vin = medium.omega_matrix(angle, mode_sorting=True)
    f = select_forward_mode(vals_in, Vin, pol)

    pos = 0.0

    for layer in structure:

        vals, vecs = layer.omega_matrix(angle, mode_sorting=True)
        invV = np.linalg.inv(vecs)

        # sample inside layer
        zloc = np.linspace(0, layer.thickness, samples_per_layer)

        for z in zloc:
            phase = np.exp(vals * k0 * z)
            fz = vecs @ (phase * (invV @ f))

            Ex, Ey, Hx, Hy = fz

            if pol == "TE":
                S = 0.5 * np.real(Ey * np.conj(Hx))
            elif pol == "TM":
                S = -0.5 * np.real(Ex * np.conj(Hy))
            else:
                raise ValueError("polarization must be TE or TM")

            xs.append(pos + z)
            Sz.append(S)

        # propagate to next interface
        P = vecs @ np.diag(np.exp(vals * k0 * layer.thickness)) @ invV
        f = P @ f
        pos += layer.thickness

    return np.array(xs), np.array(Sz)


import matplotlib.pyplot as plt

# visualization wrappers 

def plot_refractive_index_profile(
    structure,
    polarization="TE",
    angle=0.0,
    resolution=10
):
    x, n = refractive_index_profile(
        structure,
        polarization,
        angle,
        resolution
    )

    plt.step(x * 1e6, np.real(n), where="post")
    plt.xlabel("Position (µm)")
    plt.ylabel("Refractive index")
    plt.title(f"{polarization} , angle = {angle}°")
    plt.grid(True)
    plt.show()


def plot_dispersion_diagram(
    unit_cell,
    points: int = 500,
    angle: float = 0.0,
    both_polarizations: bool = True
):
    """
    Plots normalized Bloch dispersion.

    x-axis: Re(k_B / k0)
    y-axis: normalized frequency L / λ
    """

    t_distribution = [l.thickness for l in unit_cell]

    ta = (t_distribution[0]+t_distribution[-2])/2
    tb = (t_distribution[1]+t_distribution[-1])/2
    k0 = np.pi/(ta+tb)
    # wl = np.linspace(*wavelength_range, points)
    kx = np.linspace(0.001,1,1000)*k0
    wl = 2*np.pi/kx
    # k0 = 2 * np.pi / wl
    # L = sum(l.thickness for l in unit_cell)

    k_te = dispersion_relation(unit_cell, wl, angle, "TE")

    x_te = np.real(k_te / k0)
    y = 2*(ta+tb)/wl

    plt.plot(x_te, y, label="TE")

    if both_polarizations:
        k_tm = dispersion_relation(unit_cell, wl, angle, "TM")
        x_tm = np.real(k_tm / k0)
        plt.plot(x_tm, y, "--", label="TM")

    plt.xlabel(r"Re$(k_B / k_0)$")
    plt.ylabel(r"Normalized frequency $L/\lambda$")
    plt.grid(True)
    plt.legend()
    plt.show()


def plot_rta_spectrum(
    structure,
    wavelength_range: Tuple[float, float],
    points: int = 500,
    angle: float = 0.0,
    polarization: str = "TE",
    n_in: float = 1.0,
    n_out: float = 1.0,
    show_absorption: bool = True
):
    """
    Plots R/T/A spectra.
    """

    wl = np.linspace(*wavelength_range, points)

    R, T, A = rta_spectrum(
        structure,
        wl,
        angle,
        polarization,
        n_in,
        n_out
    )

    plt.plot(wl * 1e9, R, label="R")
    plt.plot(wl * 1e9, T, label="T")

    if show_absorption:
        plt.plot(wl * 1e9, A, label="A")

    plt.xlabel("Wavelength (nm)")
    plt.ylabel("Coefficient")
    plt.ylim(0, 1.05)
    plt.grid(True)
    plt.legend()
    plt.show()


import matplotlib.pyplot as plt


def plot_field_profile(
    structure,
    wavelength,
    angle=0.0,
    n_in =1.0,
    polarization="TE",
    samples_per_layer=100
):
    x, E = field_profile(
        structure,
        wavelength,
        angle,
        n_in,
        polarization,
        samples_per_layer
    )
    Emax = np.max(E)
    if Emax > 0:
        E = E / Emax
    plt.plot(x * 1e6, E)
    plt.xlabel("Position (µm)")
    plt.ylabel(f"|E| (norm., {polarization})")
    plt.grid(True)
    plt.show()

def plot_intensity_profile(
    structure,
    wavelength,
    angle=0.0,
    n_in=1.0,
    polarization="TE",
    samples_per_layer=100,
    overlay_index=False,
    index_resolution=10
):
    """
    Plots normalized intensity profile.

    If overlay_index=True, refractive index profile is shown on second axis.
    """

    x, E = field_profile(
        structure,
        wavelength,
        angle,
        n_in,
        polarization,
        samples_per_layer
    )

    I = np.abs(E)**2

    Imax = np.max(I)
    if Imax > 0:
        I = I / Imax

    fig, ax1 = plt.subplots()

    ax1.plot(x*1e6, I, label="Intensity")
    ax1.set_xlabel("Position (µm)")
    ax1.set_ylabel("Normalized Intensity")
    ax1.grid(True)

    if overlay_index:
        x_n, n = refractive_index_profile(
            structure,
            polarization,
            angle,
            index_resolution
        )

        ax2 = ax1.twinx()
        ax2.step(x_n*1e6, np.real(n), where="post",
                 color="gray", alpha=0.6,
                 label="n")

        ax2.set_ylabel("Refractive index")

    plt.title(f"{polarization} intensity profile")
    plt.show()


def plot_poynting_profile(
    structure,
    wavelength,
    angle=0.0,
    polarization="TE",
    samples_per_layer=100,
    normalize=True
):
    x, S = poynting_profile(
        structure,
        wavelength,
        angle,
        polarization,
        samples_per_layer
    )

    if normalize:
        Smax = np.max(np.abs(S))
        if Smax > 0:
            S = S / Smax

    plt.plot(x * 1e6, S)
    plt.xlabel("Position (µm)")
    plt.ylabel("Normalized $S_z$")
    plt.title(f"Poynting vector ({polarization})")
    plt.grid(True)
    plt.show()


