"""First-order secular J2 propagation with zero-mean short-period transforms.

The averaging variable is unperturbed mean longitude. A Fourier primitive of
the oscillating Gauss rates defines a near-identity mean-to-osculating map;
its six corrections have zero mean. Mean-longitude corrections include the
change in Keplerian mean motion caused by the periodic shape corrections.
These are not SGP4/TLE or Brouwer-Lyddane elements. Neglected terms are O(J2²).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from numpy.typing import ArrayLike

from ..bodies import EARTH, CelestialBody
from ..specs import BoundaryState
from .equinoctial import (
    equinoctial_elements,
    equinoctial_to_cartesian,
    gauss_matrix,
    mean_longitude,
    true_longitude,
    validate_prograde_chart,
)


@dataclass(frozen=True, slots=True)
class MeanElements:
    """Mean [p,f,g,h,k,lambda], with p in meters and unwrapped lambda in radians.

    f=e cos(Ω+ω), g=e sin(Ω+ω), h=tan(i/2)cosΩ, k=tan(i/2)sinΩ,
    lambda=Ω+ω+M. Circular/equatorial states are regular; the prograde
    chart requires 1 + cos(i) >= 1e-6 (inclination below about 179.919°).
    Use from_classical() for inputs in meters and degrees. The direct
    constructor takes dimensionless f, g, h, k and longitude in radians.
    """

    p_m: float
    f: float
    g: float
    h: float
    k: float
    mean_longitude_rad: float

    def __post_init__(self) -> None:
        values = self.as_array()
        if not np.all(np.isfinite(values)) or self.p_m <= 0 or self.e >= 1:
            raise ValueError("Mean elements require finite values, positive p, and e < 1.")

        # tan²(i/2) = h² + k². Use the same denominator as the Cartesian inverse.
        validate_prograde_chart(2.0 / (1.0 + self.h**2 + self.k**2))

    @classmethod
    def from_classical(
        cls,
        *,
        a_m: float,
        e: float,
        inclination_deg: float,
        raan_deg: float,
        argp_deg: float,
        mean_anomaly_deg: float,
    ) -> MeanElements:
        """Build a mean orbit from classical mean elements in meters and degrees.

        Use mean anomaly at the epoch. RAAN is the
        right ascension of the ascending node and argp is the argument of
        periapsis. For a circular orbit set argp_deg to zero and include its
        offset in mean_anomaly_deg. For an equatorial orbit set raan_deg to
        zero and include its offset in argp_deg. Revolution counts are retained.
        """
        if not np.isfinite(a_m) or a_m <= 0:
            raise ValueError("a_m must be finite and positive.")
        if not 0 <= e < 1:
            raise ValueError("Mean eccentricity must satisfy 0 <= e < 1.")
        if not 0 <= inclination_deg <= 180:
            raise ValueError("inclination_deg must be between 0 and 180 degrees.")
        if not np.all(np.isfinite([raan_deg, argp_deg, mean_anomaly_deg])):
            raise ValueError("RAAN, argument of periapsis and mean anomaly must be finite.")
        node = np.deg2rad(raan_deg)
        periapsis_longitude = node + np.deg2rad(argp_deg)
        tan_half_i = np.tan(np.deg2rad(inclination_deg) / 2)
        return cls(
            p_m=a_m * (1 - e**2),
            f=e * np.cos(periapsis_longitude),
            g=e * np.sin(periapsis_longitude),
            h=tan_half_i * np.cos(node),
            k=tan_half_i * np.sin(node),
            mean_longitude_rad=periapsis_longitude + np.deg2rad(mean_anomaly_deg),
        )

    @property
    def e(self) -> float:
        """Mean eccentricity, dimensionless."""
        return float(np.hypot(self.f, self.g))

    @property
    def inclination_deg(self) -> float:
        """Mean inclination relative to the central body's equator, in degrees."""
        return float(np.rad2deg(2 * np.arctan(np.hypot(self.h, self.k))))

    def as_array(self) -> np.ndarray:
        """Return [p,f,g,h,k,lambda] without wrapping longitude."""
        return np.array(
            [self.p_m, self.f, self.g, self.h, self.k, self.mean_longitude_rad], dtype=float
        )

    @property
    def a_m(self) -> float:
        """Mean semi-major axis in meters."""
        return self.p_m / (1 - self.e**2)


@dataclass(frozen=True, slots=True)
class MeanElementHistory:
    """Secular history at elapsed times in seconds from the input epoch.

    Each row of elements is [p_m, f, g, h, k, mean_longitude_rad].
    samples is the resolved Fourier grid size for Cartesian reconstruction.
    """

    times_s: np.ndarray
    elements: np.ndarray
    central_body: CelestialBody
    j2: bool
    samples: int

    def to_osculating(self) -> np.ndarray:
        """Reconstruct [R,V,t] in the central body's inertial equatorial frame."""
        rows = []
        for values, time in zip(self.elements, self.times_s, strict=True):
            state = _reconstruct(MeanElements(*values), self.central_body, self.j2, self.samples)
            rows.append(np.r_[state.r_m, state.v_mps, time])
        return np.asarray(rows)


def _check_settings(body: CelestialBody, j2: bool, samples: int | None) -> None:
    if not isinstance(body, CelestialBody):
        raise TypeError("central_body must be a CelestialBody.")
    if not isinstance(j2, bool):
        raise TypeError("j2 must be a boolean.")
    if samples is not None and (not isinstance(samples, int) or samples < 32 or samples % 2):
        raise ValueError("samples must be None or an even integer >= 32.")


def _check_perturbation(elements: MeanElements, body: CelestialBody, j2: bool) -> None:
    """Bound the first-order expansion parameter at periapsis, where it peaks."""
    periapsis_m = elements.p_m / (1 + elements.e)
    if j2 and abs(body.j2_coefficient) * (body.mean_radius_m / periapsis_m) ** 2 > 0.05:
        raise ValueError("J2 perturbation is too large for this first-order mean model.")


def _fourier_samples(e: float, requested: int | None) -> int:
    """Resolve fast periapsis motion on a grid uniform in mean longitude.

    Kepler's area law gives max(dν/dM) = sqrt(1+e)/(1-e)^(3/2).
    Aim for a true-anomaly step no larger than 2π/40 at periapsis.
    This is a resolution heuristic, not an error bound on the J2 model.
    """
    peak_rate_ratio = np.sqrt(1 + e) / (1 - e) ** 1.5
    minimum = int(np.ceil(40 * peak_rate_ratio))
    if requested is not None:
        if requested < minimum:
            warnings.warn(
                f"samples={requested} may under-resolve periapsis. "
                f"Use at least {minimum + minimum % 2} samples and check convergence.",
                RuntimeWarning,
                stacklevel=3,
            )
        return requested

    # Bound peak memory before allocating arrays proportional to the grid size.
    if minimum > 65_536:
        raise ValueError(
            "This eccentricity requires more than 65536 automatic Fourier samples. "
            "Check convergence with an explicit samples value or use numerical propagation."
        )
    # Double the grid to retain efficient FFT sizes as eccentricity increases.
    samples = 128
    while samples < minimum:
        samples *= 2
    return samples


def _j2_acceleration_ric(
    elements: np.ndarray, longitudes: np.ndarray, body: CelestialBody
) -> np.ndarray:
    """Project the Cartesian J2 acceleration onto the radial, along-track and normal axes."""
    rv = equinoctial_to_cartesian(elements, longitudes, body.mu_m3ps2)
    position, velocity = rv[:, :3], rv[:, 3:]
    distance = np.linalg.norm(position, axis=1)
    radial = position / distance[:, None]
    # This Fourier grid follows one unperturbed ellipse with a fixed plane.
    normal = np.cross(position[0], velocity[0])
    normal /= np.linalg.norm(normal)
    along_track = np.cross(normal, radial)

    z_squared = radial[:, 2] ** 2
    axis_factors = np.column_stack([5 * z_squared - 1, 5 * z_squared - 1, 5 * z_squared - 3])
    scale = 1.5 * body.j2_coefficient * body.mu_m3ps2 * body.mean_radius_m**2 / distance**5
    acceleration = scale[:, None] * position * axis_factors
    return np.column_stack(
        [
            np.sum(acceleration * radial, axis=1),
            np.sum(acceleration * along_track, axis=1),
            acceleration @ normal,
        ]
    )


def _longitude_partials(
    f: float, g: float, longitude: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the partials of mean longitude λ with respect to true longitude L, f and g.

    Write λ = ϖ + M(e, ν), with ν = L - ϖ and ϖ = atan2(g, f).
    At fixed L, dλ = (1 - ∂M/∂ν) dϖ + (∂M/∂e) de.
    """
    e = np.hypot(f, g)
    cos_l, sin_l = np.cos(longitude), np.sin(longitude)
    radius_ratio = 1 + f * cos_l + g * sin_l  # p/r
    d_mean_d_true = (1 - e**2) ** 1.5 / radius_ratio**2
    if e < 1e-7:
        # λ = L - 2 f sin L + 2 g cos L + O(e²). Avoid division by e at circularity.
        return d_mean_d_true, -2 * sin_l, 2 * cos_l

    true_anomaly = longitude - np.arctan2(g, f)
    eccentric_anomaly = np.arctan2(
        np.sqrt(1 - e**2) * np.sin(true_anomaly), e + np.cos(true_anomaly)
    )
    # Differentiate M = E - e sin E at fixed true anomaly.
    d_mean_d_e = (
        -np.sin(eccentric_anomaly) * (2 - e * np.cos(eccentric_anomaly) - e**2) / (1 - e**2)
    )
    d_lambda_d_f = d_mean_d_e * f / e - (1 - d_mean_d_true) * g / e**2
    d_lambda_d_g = d_mean_d_e * g / e + (1 - d_mean_d_true) * f / e**2
    return d_mean_d_true, d_lambda_d_f, d_lambda_d_g


def _rates(elements: np.ndarray, longitudes: np.ndarray, body: CelestialBody) -> np.ndarray:
    """J2 contributions to [p, f, g, h, k, λ] rates, excluding Keplerian motion."""
    p, f, g, h, k = elements
    acceleration = _j2_acceleration_ric(elements, longitudes, body)
    gauss = gauss_matrix(elements, longitudes, body.mu_m3ps2)
    shape_rates = np.einsum("nij,nj->ni", gauss, acceleration)

    # Only the normal acceleration directly perturbs true longitude in Gauss' equations.
    cos_l, sin_l = np.cos(longitudes), np.sin(longitudes)
    radius_ratio = 1 + f * cos_l + g * sin_l
    true_longitude_rate = (
        np.sqrt(p / body.mu_m3ps2) * (h * sin_l - k * cos_l) / radius_ratio * acceleration[:, 2]
    )
    d_lambda_d_l, d_lambda_d_f, d_lambda_d_g = _longitude_partials(f, g, longitudes)
    mean_longitude_rate = (
        d_lambda_d_l * true_longitude_rate
        + d_lambda_d_f * shape_rates[:, 1]
        + d_lambda_d_g * shape_rates[:, 2]
    )
    return np.column_stack([shape_rates, mean_longitude_rate])


def _periodic_correction(mean: MeanElements, body: CelestialBody, samples: int) -> np.ndarray:
    """Integrate the oscillating Gauss rates over one unperturbed revolution."""
    mean_motion = np.sqrt(body.mu_m3ps2 / mean.a_m**3)
    angles = np.arange(samples) * (2 * np.pi / samples)
    elements = mean.as_array()[:5]
    longitudes = true_longitude(elements, angles)
    rates = _rates(elements, longitudes, body)

    # For each harmonic exp(i k λ), d/dt = i k n. Divide by i k n to integrate.
    # Leave mode zero at zero: secular drift belongs to the mean propagator.
    modes = np.fft.fftfreq(samples, d=1 / samples)
    frequency = 1j * modes[1:] * mean_motion
    correction = np.zeros((samples, 6), dtype=complex)
    shape_spectrum = np.fft.fft(rates[:, :5], axis=0, norm="forward")
    correction[1:, :5] = shape_spectrum[1:] / frequency[:, None]

    # The periodic change in a = p/(1-e²) also changes n = sqrt(mu/a³).
    # Include δn = ∇n · δ[p,f,g] in λ̇ before integrating the sixth component.
    shape_delta = np.fft.ifft(correction[:, :3], axis=0, norm="forward").real
    gradient_n = mean_motion * np.array(
        [-1.5 / mean.p_m, -3 * mean.f / (1 - mean.e**2), -3 * mean.g / (1 - mean.e**2)]
    )
    longitude_rate = rates[:, 5] + shape_delta @ gradient_n
    longitude_spectrum = np.fft.fft(longitude_rate, norm="forward")
    correction[1:, 5] = longitude_spectrum[1:] / frequency

    # Evaluate the six real Fourier series at the requested orbital phase.
    return (np.exp(1j * modes * mean.mean_longitude_rad) @ correction).real


def osculating_to_mean(
    state: BoundaryState,
    *,
    central_body: CelestialBody = EARTH,
    j2: bool = True,
    samples: int | None = None,
) -> MeanElements:
    """Invert the first-order zero-mean Fourier J2 map by fixed-point iteration.

    Inputs are central-body inertial Cartesian coordinates in SI units. This
    is an approximate dynamical model, not an average of Cartesian positions
    over a numerically propagated orbit. The inverse iteration solves the
    truncated map; it does not restore its neglected second-order physics.
    Cartesian states do not retain revolution counts: the returned longitude
    is near its principal branch. Propagation keeps subsequent revolutions.
    Leave samples at None for an eccentricity-dependent Fourier grid or
    specify the same even grid size (at least 32) in both directions.
    """
    _check_settings(central_body, j2, samples)
    elements, longitude = equinoctial_elements(np.r_[state.r_m, state.v_mps], central_body.mu_m3ps2)
    osculating = np.r_[elements, mean_longitude(elements, longitude)]
    osculating[5] = (osculating[5] + np.pi) % (2 * np.pi) - np.pi
    current = MeanElements(*osculating)
    _check_perturbation(current, central_body, j2)
    if not j2 or central_body.j2_coefficient == 0:
        return current

    # Invert x_osc = x_mean + δ(x_mean). Normalize the length component
    # so the convergence test compares dimensionless changes in all six entries.
    scale = np.array([elements[0], 1, 1, 1, 1, 1])
    grid_size = _fourier_samples(current.e, samples)
    for _ in range(20):
        updated = osculating - _periodic_correction(current, central_body, grid_size)
        change = (updated - current.as_array()) / scale
        current = MeanElements(*updated)
        _check_perturbation(current, central_body, j2)
        if samples is None:
            grid_size = _fourier_samples(current.e, None)
        if np.max(np.abs(change)) < 1e-12:
            return current
    raise ValueError(
        "Mean/osculating conversion did not converge; increase samples or use numerical propagation."
    )


def mean_to_osculating(
    elements: MeanElements,
    *,
    central_body: CelestialBody = EARTH,
    j2: bool = True,
    samples: int | None = None,
) -> BoundaryState:
    """Reconstruct a Cartesian boundary state in meters and meters per second.

    With J2 enabled, samples=None selects a Fourier grid from eccentricity.
    An even integer >= 32 fixes the grid. Coarse overrides emit a RuntimeWarning.
    Set j2=False for a Keplerian conversion with no periodic correction.
    """
    _check_settings(central_body, j2, samples)
    _check_perturbation(elements, central_body, j2)
    grid_size = _fourier_samples(elements.e, samples) if j2 and central_body.j2_coefficient else 0
    return _reconstruct(elements, central_body, j2, grid_size)


def _reconstruct(mean: MeanElements, body: CelestialBody, j2: bool, samples: int) -> BoundaryState:
    """Apply a previously selected grid to a single state or a history row."""
    values = mean.as_array()
    if j2 and body.j2_coefficient:
        values += _periodic_correction(mean, body, samples)
        corrected = MeanElements(*values)
        _check_perturbation(corrected, body, j2)
    longitude = true_longitude(values[:5], values[5])
    rv = equinoctial_to_cartesian(values[:5], longitude, body.mu_m3ps2)
    return BoundaryState(rv[:3], rv[3:])


def propagate_mean_elements(
    initial: MeanElements,
    times_s: ArrayLike,
    *,
    central_body: CelestialBody = EARTH,
    j2: bool = True,
    samples: int | None = None,
) -> MeanElementHistory:
    """Propagate first-order secular J2 rates; no thrust or other perturbations.

    Times are finite, strictly monotonic seconds relative to the initial mean
    elements, and may be positive or negative. Mean a/e/i remain constant.
    Node, periapsis, and mean anomaly drift at their first-order secular rates.
    samples controls only the Fourier grid for history.to_osculating().
    The history records the selected grid size, or zero when J2 is inactive.
    """
    _check_settings(central_body, j2, samples)
    _check_perturbation(initial, central_body, j2)
    coefficient = central_body.j2_coefficient if j2 else 0.0
    grid_size = _fourier_samples(initial.e, samples) if coefficient else 0
    times = np.asarray(times_s, dtype=float)
    if times.ndim != 1 or not times.size or not np.all(np.isfinite(times)):
        raise ValueError("times_s must be a nonempty finite one-dimensional array.")
    if len(times) > 1 and not (np.all(np.diff(times) > 0) or np.all(np.diff(times) < 0)):
        raise ValueError("times_s must be strictly monotonic.")
    p, f, g, h, k, longitude = initial.as_array()
    n = np.sqrt(central_body.mu_m3ps2 / initial.a_m**3)
    cos_i = (1 - h * h - k * k) / (1 + h * h + k * k)
    factor = 0.75 * coefficient * n * (central_body.mean_radius_m / p) ** 2
    node_rate = -2 * factor * cos_i
    periapsis_rate = factor * (5 * cos_i * cos_i - 1)
    anomaly_rate = n + factor * np.sqrt(1 - f * f - g * g) * (3 * cos_i * cos_i - 1)
    # Rotate (f, g) by the change in longitude of periapsis and (h, k) by
    # the change in node. Neither angle needs to be extracted at e=0 or i=0.
    periapsis_shift = (node_rate + periapsis_rate) * times
    node_shift = node_rate * times
    rows = np.column_stack(
        [
            np.full_like(times, p),
            f * np.cos(periapsis_shift) - g * np.sin(periapsis_shift),
            f * np.sin(periapsis_shift) + g * np.cos(periapsis_shift),
            h * np.cos(node_shift) - k * np.sin(node_shift),
            h * np.sin(node_shift) + k * np.cos(node_shift),
            longitude + (node_rate + periapsis_rate + anomaly_rate) * times,
        ]
    )
    return MeanElementHistory(times.copy(), rows, central_body, j2, grid_size)
