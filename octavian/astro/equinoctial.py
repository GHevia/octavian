"""Modified equinoctial conversions and Gauss variational equations."""

from __future__ import annotations

import numpy as np


def validate_prograde_chart(one_plus_cos_i: float) -> None:
    """Guard the denominator used to recover h and k from the orbit normal."""
    if one_plus_cos_i < 1e-6:
        raise ValueError(
            "Inclination too close to the retrograde singularity. "
            "The prograde equinoctial chart requires 1 + cos(i) >= 1e-6."
        )


def _orbital_basis(h: float, k: float) -> tuple[np.ndarray, np.ndarray]:
    """Unit vectors along true longitudes 0 and π/2 in the orbital plane."""
    denominator = 1 + h * h + k * k
    f_basis = np.array([1 + h * h - k * k, 2 * h * k, -2 * k]) / denominator
    g_basis = np.array([2 * h * k, 1 - h * h + k * k, 2 * h]) / denominator
    return f_basis, g_basis


def equinoctial_elements(rv: np.ndarray, mu: float) -> tuple[np.ndarray, float]:
    """Return modified equinoctial [p,f,g,h,k] and true longitude."""
    rv = np.asarray(rv, dtype=float)
    if rv.shape != (6,) or not np.all(np.isfinite(rv)) or not np.isfinite(mu) or mu <= 0:
        raise ValueError(
            "Equinoctial conversion requires a finite six-component state and positive mu."
        )
    r, v = rv[:3], rv[3:6]
    radius = np.linalg.norm(r)
    momentum = np.cross(r, v)
    magnitude = np.linalg.norm(momentum)
    if radius <= 0 or magnitude <= 0:
        raise ValueError("Equinoctial conversion requires nonzero radius and angular momentum.")
    normal = momentum / magnitude
    validate_prograde_chart(1.0 + normal[2])
    h, k = -normal[1] / (1 + normal[2]), normal[0] / (1 + normal[2])
    f_basis, g_basis = _orbital_basis(h, k)
    eccentricity = np.cross(v, momentum) / mu - r / radius
    f, g = eccentricity @ f_basis, eccentricity @ g_basis
    if f * f + g * g >= 1:
        raise ValueError("Equinoctial conversion requires a bound elliptic orbit.")
    return np.array([magnitude * magnitude / mu, f, g, h, k]), float(
        np.arctan2(r @ g_basis, r @ f_basis)
    )


def gauss_matrix(elements: np.ndarray, longitude: np.ndarray, mu: float) -> np.ndarray:
    """Map radial, along-track and normal acceleration to [p, f, g, h, k] rates.

    The last two matrix dimensions are the five elements and three acceleration
    components. The common factors w = p/r and q = h sin L − k cos L use true
    longitude L. A leading dimension can index an entire orbit.
    """
    p, f, g, h, k = np.moveaxis(elements, -1, 0)
    c, s = np.cos(longitude), np.sin(longitude)
    w = 1 + f * c + g * s
    q = h * s - k * c
    zero = np.zeros_like(w)
    rows = [
        np.stack([zero, 2 * p / w, zero], axis=-1),
        np.stack([s + zero, ((w + 1) * c + f) / w, -q * g / w], axis=-1),
        np.stack([-c + zero, ((w + 1) * s + g) / w, q * f / w], axis=-1),
        np.stack([zero, zero, (1 + h * h + k * k) * c / (2 * w)], axis=-1),
        np.stack([zero, zero, (1 + h * h + k * k) * s / (2 * w)], axis=-1),
    ]
    return np.stack(rows, axis=-2) * np.sqrt(p / mu)[..., None, None]


def equinoctial_to_cartesian(
    elements: np.ndarray, longitude: float | np.ndarray, mu: float
) -> np.ndarray:
    """Convert fixed [p, f, g, h, k] to Cartesian rows at one or many true longitudes."""
    p, f, g, h, k = elements
    f_basis, g_basis = _orbital_basis(h, k)
    cos_l, sin_l = np.cos(longitude), np.sin(longitude)
    radius = p / (1 + f * cos_l + g * sin_l)
    # The final axis holds the three Cartesian components for each longitude.
    position = radius[..., None] * (cos_l[..., None] * f_basis + sin_l[..., None] * g_basis)
    velocity = np.sqrt(mu / p) * (
        -(sin_l + g)[..., None] * f_basis + (cos_l + f)[..., None] * g_basis
    )
    return np.concatenate([position, velocity], axis=-1)


def mean_longitude(elements: np.ndarray, longitude: float) -> float:
    """Convert true longitude L = ϖ + ν to mean longitude λ = ϖ + M in radians."""
    e = np.hypot(elements[1], elements[2])
    if e < 1e-10:
        return longitude
    periapsis = np.arctan2(elements[2], elements[1])
    true_anomaly = longitude - periapsis
    eccentric_anomaly = np.arctan2(
        np.sqrt(1 - e * e) * np.sin(true_anomaly), e + np.cos(true_anomaly)
    )
    return periapsis + eccentric_anomaly - e * np.sin(eccentric_anomaly)


def true_longitude(elements: np.ndarray, mean: float | np.ndarray) -> float | np.ndarray:
    """Solve Kepler's equation for one mean longitude or a grid on a fixed orbit."""
    e = np.hypot(elements[1], elements[2])
    if e < 1e-10:
        return mean
    periapsis = np.arctan2(elements[2], elements[1])
    mean_anomaly = (mean - periapsis + np.pi) % (2 * np.pi) - np.pi
    # Start Newton's method away from the small derivative near periapsis.
    eccentric_anomaly = mean_anomaly + np.copysign(0.85 * e, np.sin(mean_anomaly))
    for _ in range(20):
        residual = eccentric_anomaly - e * np.sin(eccentric_anomaly) - mean_anomaly
        update = residual / (1 - e * np.cos(eccentric_anomaly))
        eccentric_anomaly -= update
        if np.all(np.abs(update) < 1e-12):
            break
    else:
        raise ValueError("Kepler's equation did not converge for the supplied mean longitude.")
    true_anomaly = np.arctan2(
        np.sqrt(1 - e * e) * np.sin(eccentric_anomaly), np.cos(eccentric_anomaly) - e
    )
    return periapsis + true_anomaly
