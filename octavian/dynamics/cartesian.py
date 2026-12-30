"""Cartesian ASSET equations with optional forces and thrust."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from .._asset import ast, oc, require_asset, vf
from .._control_dynamics import thrust_vector_and_rate
from ..control import ThrustControl
from ..forces import (
    SOLAR_PRESSURE_AT_1_AU_NPM2,
    Cannonball,
    ExponentialAtmosphere,
)
from ..gravity import SphericalHarmonics
from .forces import ThirdBodyTable
from .forces.gravity import _gravity_acceleration
from .forces.translation import _translational_acceleration


def _require_asset() -> None:
    """Require ASSET before constructing a backend ODE."""
    require_asset("ASSET-backed dynamics")


class TwoBodyECI(oc.ODEBase if oc is not None else object):
    """Two-body point-mass gravity in ECI.

    ``backend="cpp"`` (default) uses ASSET's specialized C++ Kepler
    integrator for propagation. ``backend="expression"`` uses the generic
    ASSET expression integrator. Both run without Python force callbacks;
    phase construction retains the existing expressions and variable groups.

    ODE state has 6 components: ``[r(3), v(3)]``.
    Time is the *phase time variable* (``ODEArguments.TVar()``), not a state component.

    Vgroups:
        - ``R``: position (3)
        - ``V``: velocity (3)
        - ``t``: phase time variable
    """

    def __init__(self, *, mu_m3ps2: float, backend: str = "cpp") -> None:
        _require_asset()
        if backend not in {"cpp", "expression"}:
            raise ValueError("TwoBodyECI backend must be 'cpp' or 'expression'")
        self.mu = float(mu_m3ps2)
        if not np.isfinite(self.mu) or self.mu <= 0:
            raise ValueError("mu_m3ps2 must be finite and positive")
        self.backend = backend
        self._native_ode = ast.Astro.Kepler.ode(self.mu) if backend == "cpp" else None

        XtU = oc.ODEArguments(6, 0)  # 6 states, 0 controls
        R = XtU.XVec().head(3)
        V = XtU.XVec().segment(3, 3)

        A = _gravity_acceleration(R, mu_m3ps2=self.mu)

        ode = vf.stack([V, A])

        Vgroups = {
            ("R", "Position"): R,
            ("V", "Velocity"): V,
            ("t", "time"): XtU.TVar(),
            "RV": [0, 1, 2, 3, 4, 5],
        }

        super().__init__(ode, 6, 0, Vgroups=Vgroups)

    def integrator(self, *args):
        """Create an ASSET integrator with ``step_s`` or ``method, step_s``.

        The C++ backend specializes the complete adaptive integration loop
        for point-mass dynamics. The returned integrator supports ASSET's
        existing tolerance controls, ``integrate``, and ``integrate_dense``.
        """
        if self._native_ode is not None:
            return self._native_ode.integrator(*args)
        return super().integrator(*args)


class PerturbedECI(oc.ODEBase if oc is not None else object):
    """Point-mass gravity with optional perturbation accelerations.

    Currently implemented perturbations:
        - J2 zonal harmonic or a fully normalized spherical-harmonic field
        - Sun and Moon third-body point-mass gravity through interpolation tables
        - Exponential-atmosphere cannonball drag
        - Cannonball solar radiation pressure

    The state is ``[r(3), v(3)]``. Time remains ASSET's phase time variable, not
    a state, which is why ephemeris tables are sampled with ``XtU.TVar()``.
    Spacecraft mass is constant in this coast formulation.
    """

    def __init__(
        self,
        *,
        mu_m3ps2: float = 3.986004418e14,
        j2: bool = False,
        spherical_harmonics: SphericalHarmonics | None = None,
        central_body_radius_m: float = 6_378_136.3,
        j2_coefficient: float = 1.08262668e-3,
        third_body_tables: Sequence[ThirdBodyTable] = (),
        spacecraft_mass_kg: float = 1.0,
        cannonball: Cannonball | None = None,
        drag: bool = False,
        srp: bool = False,
        atmosphere: ExponentialAtmosphere | None = None,
        sun_table: ThirdBodyTable | None = None,
        solar_pressure_at_1au_Npm2: float = SOLAR_PRESSURE_AT_1_AU_NPM2,
    ) -> None:
        _require_asset()
        self.mu = (
            spherical_harmonics.resolve_mu(mu_m3ps2)
            if spherical_harmonics is not None
            else float(mu_m3ps2)
        )

        XtU = oc.ODEArguments(6, 0)
        R = XtU.XVec().head(3)
        V = XtU.XVec().segment(3, 3)

        A = _translational_acceleration(
            R,
            V,
            float(spacecraft_mass_kg),
            mu_m3ps2=self.mu,
            include_j2=bool(j2),
            spherical_harmonics=spherical_harmonics,
            central_body_radius_m=float(central_body_radius_m),
            j2_coefficient=float(j2_coefficient),
            time_var=XtU.TVar(),
            third_body_tables=tuple(third_body_tables),
            include_drag=bool(drag),
            include_srp=bool(srp),
            cannonball=cannonball,
            atmosphere=atmosphere,
            sun_table=sun_table,
            solar_pressure_at_1au_Npm2=solar_pressure_at_1au_Npm2,
        )
        ode = vf.stack([V, A])

        Vgroups = {
            ("R", "Position"): R,
            ("V", "Velocity"): V,
            ("t", "time"): XtU.TVar(),
            "RV": [0, 1, 2, 3, 4, 5],
        }

        super().__init__(ode, 6, 0, Vgroups=Vgroups)


class MassCoastECI(oc.ODEBase if oc is not None else object):
    """Ballistic coast dynamics carrying spacecraft mass as a constant state.

    This ODE is used between finite-burn phases so ASSET continuity links can
    preserve the spacecraft mass state across burn-coast-burn transfers. The
    mass derivative is identically zero; translational acceleration still uses
    the configured gravity and perturbation model. A phase using Euler thrust
    control also carries its kinematic attitude through the coast.
    """

    def __init__(
        self,
        *,
        mu_m3ps2: float = 3.986004418e14,
        j2: bool = False,
        spherical_harmonics: SphericalHarmonics | None = None,
        central_body_radius_m: float = 6_378_136.3,
        j2_coefficient: float = 1.08262668e-3,
        third_body_tables: Sequence[ThirdBodyTable] = (),
        thrust_control: ThrustControl | None = None,
        cannonball: Cannonball | None = None,
        drag: bool = False,
        srp: bool = False,
        atmosphere: ExponentialAtmosphere | None = None,
        sun_table: ThirdBodyTable | None = None,
        solar_pressure_at_1au_Npm2: float = SOLAR_PRESSURE_AT_1_AU_NPM2,
    ) -> None:
        _require_asset()
        self.mu = (
            spherical_harmonics.resolve_mu(mu_m3ps2)
            if spherical_harmonics is not None
            else float(mu_m3ps2)
        )
        control_config = thrust_control or ThrustControl.vector()
        carries_attitude = control_config.carries_attitude

        state_dim = 10 if carries_attitude else 7
        control_dim = 3 if carries_attitude else 0
        XtU = oc.ODEArguments(state_dim, control_dim)
        X = XtU.XVec()
        R = X.head(3)
        V = X.segment(3, 3)
        M = X[6]
        attitude = X.segment(7, 3) if carries_attitude else None
        slew_control = XtU.UVec() if carries_attitude else None
        attitude_rate = (
            float(control_config.max_slew_rate_radps) * slew_control
            if slew_control is not None
            else None
        )

        A = _translational_acceleration(
            R,
            V,
            M,
            mu_m3ps2=self.mu,
            include_j2=bool(j2),
            spherical_harmonics=spherical_harmonics,
            central_body_radius_m=float(central_body_radius_m),
            j2_coefficient=float(j2_coefficient),
            time_var=XtU.TVar(),
            third_body_tables=tuple(third_body_tables),
            include_drag=bool(drag),
            include_srp=bool(srp),
            cannonball=cannonball,
            atmosphere=atmosphere,
            sun_table=sun_table,
            solar_pressure_at_1au_Npm2=solar_pressure_at_1au_Npm2,
        )
        ode_terms = [V, A, M * 0.0]
        if attitude_rate is not None:
            ode_terms.append(attitude_rate)
        ode = vf.stack(ode_terms)

        Vgroups = {
            ("R", "Position"): R,
            ("V", "Velocity"): V,
            ("M", "Mass"): [6],
            ("t", "time"): XtU.TVar(),
            "RV": [0, 1, 2, 3, 4, 5],
        }
        if attitude is not None and attitude_rate is not None and slew_control is not None:
            Vgroups[("Attitude", "EulerAngles")] = attitude
            Vgroups[("AttitudeRate", "EulerRates")] = attitude_rate
            Vgroups[("SlewControl", "NormalizedAttitudeRate")] = slew_control
            Vgroups["Yaw"] = attitude[0]
            Vgroups["Pitch"] = attitude[1]
            Vgroups["Roll"] = attitude[2]

        super().__init__(ode, state_dim, control_dim, Vgroups=Vgroups)


class FiniteThrustECI(oc.ODEBase if oc is not None else object):
    """Finite-thrust dynamics with configurable direction representation.

    The default retains the original three-component inertial vector-throttle
    control. RIC vectors are rotated into inertial coordinates from the current
    state. Fixed direction uses one scalar throttle. Euler mode augments the
    state with yaw, pitch, and roll and uses throttle plus three angular rates.
    """

    def __init__(
        self,
        *,
        mu_m3ps2: float = 3.986004418e14,
        thrust_N: float,
        isp_s: float,
        j2: bool = False,
        spherical_harmonics: SphericalHarmonics | None = None,
        central_body_radius_m: float = 6_378_136.3,
        j2_coefficient: float = 1.08262668e-3,
        third_body_tables: Sequence[ThirdBodyTable] = (),
        g0_mps2: float = 9.80665,
        thrust_control: ThrustControl | None = None,
        cannonball: Cannonball | None = None,
        drag: bool = False,
        srp: bool = False,
        atmosphere: ExponentialAtmosphere | None = None,
        sun_table: ThirdBodyTable | None = None,
        solar_pressure_at_1au_Npm2: float = SOLAR_PRESSURE_AT_1_AU_NPM2,
    ) -> None:
        _require_asset()
        self.mu = (
            spherical_harmonics.resolve_mu(mu_m3ps2)
            if spherical_harmonics is not None
            else float(mu_m3ps2)
        )
        self.thrust_N = float(thrust_N)
        self.isp_s = float(isp_s)
        self.g0_mps2 = float(g0_mps2)

        if self.thrust_N <= 0.0:
            raise ValueError("FiniteThrustECI requires thrust_N > 0.")
        if self.isp_s <= 0.0:
            raise ValueError("FiniteThrustECI requires isp_s > 0.")

        control_config = thrust_control or ThrustControl.vector()
        carries_attitude = control_config.carries_attitude
        state_dim = 10 if carries_attitude else 7
        control_dim = (
            4
            if control_config.representation == "euler"
            else 1
            if control_config.representation == "fixed"
            else 3
        )
        XtU = oc.ODEArguments(state_dim, control_dim)
        X = XtU.XVec()
        U = XtU.UVec()
        R = X.head(3)
        V = X.segment(3, 3)
        M = X[6]
        attitude = X.segment(7, 3) if carries_attitude else None

        environment_acceleration = _translational_acceleration(
            R,
            V,
            M,
            mu_m3ps2=self.mu,
            include_j2=bool(j2),
            spherical_harmonics=spherical_harmonics,
            central_body_radius_m=float(central_body_radius_m),
            j2_coefficient=float(j2_coefficient),
            time_var=XtU.TVar(),
            third_body_tables=tuple(third_body_tables),
            include_drag=bool(drag),
            include_srp=bool(srp),
            cannonball=cannonball,
            atmosphere=atmosphere,
            sun_table=sun_table,
            solar_pressure_at_1au_Npm2=solar_pressure_at_1au_Npm2,
        )
        thrust_vector, throttle, attitude_rate = thrust_vector_and_rate(
            control_config,
            controls=U,
            position=R,
            velocity=V,
            attitude=attitude,
        )
        thrust_acceleration = (self.thrust_N / M) * thrust_vector
        mass_flow = -(self.thrust_N / (self.isp_s * self.g0_mps2)) * throttle
        ode_terms = [V, environment_acceleration + thrust_acceleration, mass_flow]
        if attitude_rate is not None:
            ode_terms.append(attitude_rate)
        ode = vf.stack(ode_terms)

        Vgroups = {
            ("R", "Position"): R,
            ("V", "Velocity"): V,
            ("M", "Mass"): [6],
            ("t", "time"): XtU.TVar(),
            "RV": [0, 1, 2, 3, 4, 5],
        }
        if control_config.representation == "vector":
            Vgroups[("U", "Control", "Thrust")] = U
        else:
            Vgroups["Throttle"] = vf.stack([U[0]])
        if attitude is not None and attitude_rate is not None:
            Vgroups[("Attitude", "EulerAngles")] = attitude
            Vgroups[("AttitudeRate", "EulerRates")] = attitude_rate
            Vgroups[("SlewControl", "NormalizedAttitudeRate")] = U.segment(1, 3)
            Vgroups["Yaw"] = attitude[0]
            Vgroups["Pitch"] = attitude[1]
            Vgroups["Roll"] = attitude[2]

        super().__init__(ode, state_dim, control_dim, Vgroups=Vgroups)


# Compatibility name for code written before the powered dynamics were made
# propulsion-neutral.
ChemicalBurnECI = FiniteThrustECI
