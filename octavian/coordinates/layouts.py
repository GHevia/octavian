"""Named state and control layouts used at the compiler boundary."""

from __future__ import annotations

from dataclasses import dataclass, replace


@dataclass(frozen=True, slots=True)
class StateLayout:
    """Describe state/control columns without hard-coded solver indices.

    Group indices refer to either state or control columns. Time remains the
    ASSET phase-time column immediately after the state columns and is exposed
    through :attr:`time_column`. Each entry in ``linked_states`` pairs an
    additional state group with its ASSET variable group for continuity
    across compatible phases. Controls are independent on each phase.
    """

    name: str
    state_names: tuple[str, ...]
    control_names: tuple[str, ...] = ()
    state_groups: tuple[tuple[str, tuple[int, ...]], ...] = ()
    control_groups: tuple[tuple[str, tuple[int, ...]], ...] = ()
    linked_states: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if not str(self.name).strip():
            raise ValueError("StateLayout.name must not be empty")
        _validate_names("state_names", self.state_names)
        _validate_names("control_names", self.control_names, allow_empty=True)
        _validate_groups("state_groups", self.state_groups, len(self.state_names))
        _validate_groups("control_groups", self.control_groups, len(self.control_names))

        linked_groups = set()
        asset_names = set()
        for group, asset_name in self.linked_states:
            if not self.has_state_group(group):
                raise ValueError(f"Cannot link unknown state group {group!r}")
            if group.strip().lower() in linked_groups:
                raise ValueError(f"State group {group!r} can only be linked once")
            if not asset_name.strip() or asset_name in asset_names:
                raise ValueError("Linked ASSET group names must be non-empty and unique")
            linked_groups.add(group.strip().lower())
            asset_names.add(asset_name)

    @property
    def row_width(self) -> int:
        """Number of entries in a native [states, time, controls] row."""
        return self.state_dim + 1 + self.control_dim

    @property
    def state_dim(self) -> int:
        """Return the number of differential states."""
        return len(self.state_names)

    @property
    def control_dim(self) -> int:
        """Return the number of controls."""
        return len(self.control_names)

    @property
    def time_column(self) -> int:
        """Return the trajectory column containing phase time."""
        return self.state_dim

    def has_state_group(self, group: str) -> bool:
        """Whether this layout carries the requested group of states."""
        normalized = group.strip().lower()
        return any(name.lower() == normalized for name, _ in self.state_groups)

    def state_indices(self, group: str) -> tuple[int, ...]:
        """Return state indices for a named semantic group."""
        return _find_group(self.state_groups, group, "state")

    def has_control_group(self, group: str) -> bool:
        """Whether this layout declares the requested control group."""
        normalized = group.strip().lower()
        return any(name.lower() == normalized for name, _ in self.control_groups)

    def control_indices(self, group: str) -> tuple[int, ...]:
        """Return control indices for a named semantic group."""
        return _find_group(self.control_groups, group, "control")

    def public_rvt_columns(self) -> tuple[int, ...]:
        """Return position, velocity, and time columns for Cartesian reporting."""
        return self.state_indices("position") + self.state_indices("velocity") + (self.time_column,)


def _validate_names(label: str, names: tuple[str, ...], *, allow_empty: bool = False) -> None:
    if not names and not allow_empty:
        raise ValueError(f"StateLayout.{label} must not be empty")
    normalized = [str(name).strip() for name in names]
    if any(not name for name in normalized):
        raise ValueError(f"StateLayout.{label} entries must not be empty")
    if len(set(normalized)) != len(normalized):
        raise ValueError(f"StateLayout.{label} entries must be unique")


def _validate_groups(
    label: str,
    groups: tuple[tuple[str, tuple[int, ...]], ...],
    dimension: int,
) -> None:
    names = [str(name).strip().lower() for name, _ in groups]
    if any(not name for name in names) or len(set(names)) != len(names):
        raise ValueError(f"StateLayout.{label} names must be non-empty and unique")
    for name, indices in groups:
        if not indices:
            raise ValueError(f"StateLayout group {name!r} must contain at least one index")
        if len(set(indices)) != len(indices):
            raise ValueError(f"StateLayout group {name!r} contains duplicate indices")
        if any(index < 0 or index >= dimension for index in indices):
            raise ValueError(f"StateLayout group {name!r} contains an out-of-range index")


def _find_group(
    groups: tuple[tuple[str, tuple[int, ...]], ...],
    requested: str,
    kind: str,
) -> tuple[int, ...]:
    normalized = str(requested).strip().lower()
    for name, indices in groups:
        if name.lower() == normalized:
            return indices
    raise KeyError(f"Unknown {kind} group {requested!r}")


_CARTESIAN_STATES = ("rx", "ry", "rz", "vx", "vy", "vz")
_CARTESIAN_GROUPS = (
    ("position", (0, 1, 2)),
    ("velocity", (3, 4, 5)),
)

CARTESIAN = StateLayout(
    name="cartesian",
    state_names=_CARTESIAN_STATES,
    state_groups=_CARTESIAN_GROUPS,
)

RELATIVE_CARTESIAN = StateLayout(
    name="relative_cartesian",
    state_names=("x", "y", "z", "xdot", "ydot", "zdot"),
    state_groups=_CARTESIAN_GROUPS,
)

COUPLED_RELATIVE_ECI = StateLayout(
    name="coupled_relative_eci",
    state_names=(
        "chief_rx",
        "chief_ry",
        "chief_rz",
        "chief_vx",
        "chief_vy",
        "chief_vz",
        "deputy_rx",
        "deputy_ry",
        "deputy_rz",
        "deputy_vx",
        "deputy_vy",
        "deputy_vz",
    ),
    state_groups=(
        ("chief_position", (0, 1, 2)),
        ("chief_velocity", (3, 4, 5)),
        ("deputy_position", (6, 7, 8)),
        ("deputy_velocity", (9, 10, 11)),
    ),
)

COUPLED_RELATIVE_RIC = StateLayout(
    name="coupled_relative_ric",
    state_names=(
        "chief_rx",
        "chief_ry",
        "chief_rz",
        "chief_vx",
        "chief_vy",
        "chief_vz",
        "relative_r",
        "relative_i",
        "relative_c",
        "relative_rdot",
        "relative_idot",
        "relative_cdot",
    ),
    state_groups=(
        ("chief_position", (0, 1, 2)),
        ("chief_velocity", (3, 4, 5)),
        ("position", (6, 7, 8)),
        ("velocity", (9, 10, 11)),
    ),
)

DAMICO_RELATIVE_ELEMENTS = StateLayout(
    name="damico_relative_elements",
    state_names=(
        "delta_a",
        "delta_lambda",
        "delta_ex",
        "delta_ey",
        "delta_ix",
        "delta_iy",
    ),
    state_groups=(
        ("relative_elements", (0, 1, 2, 3, 4, 5)),
        ("delta_a", (0,)),
        ("delta_lambda", (1,)),
        ("delta_ex", (2,)),
        ("delta_ey", (3,)),
        ("delta_ix", (4,)),
        ("delta_iy", (5,)),
    ),
)

CLASSICAL_RELATIVE_ELEMENTS = StateLayout(
    name="classical_relative_elements",
    state_names=(
        "delta_a_m",
        "delta_e",
        "delta_i",
        "delta_raan",
        "delta_argp",
        "delta_mean_anomaly",
    ),
    state_groups=(
        ("relative_elements", (0, 1, 2, 3, 4, 5)),
        ("delta_a_m", (0,)),
        ("delta_e", (1,)),
        ("delta_i", (2,)),
        ("delta_raan", (3,)),
        ("delta_argp", (4,)),
        ("delta_mean_anomaly", (5,)),
    ),
)


def _with_mass(base: StateLayout) -> StateLayout:
    return replace(
        base,
        name=base.name + "_mass",
        state_names=(*base.state_names, "mass"),
        state_groups=(*base.state_groups, ("mass", (base.state_dim,))),
        linked_states=(*base.linked_states, ("mass", "M")),
    )


def _with_vector_thrust(base: StateLayout) -> StateLayout:
    return replace(
        base,
        name=base.name + "_thrust",
        control_names=("thrust_x", "thrust_y", "thrust_z"),
        control_groups=(("thrust", (0, 1, 2)),),
    )


def _with_fixed_thrust(base: StateLayout) -> StateLayout:
    return replace(
        base,
        name=base.name + "_fixed_thrust",
        control_names=("throttle",),
        control_groups=(("throttle", (0,)),),
    )


def _with_euler_rates(base: StateLayout, *, powered: bool) -> StateLayout:
    angles = tuple(range(base.state_dim, base.state_dim + 3))
    rates = ("yaw_rate", "pitch_rate", "roll_rate")
    if powered:
        controls = ("throttle", *rates)
        groups = (("throttle", (0,)), ("attitude_rate", (1, 2, 3)))
    else:
        controls = rates
        groups = (("attitude_rate", (0, 1, 2)),)
    return replace(
        base,
        name=base.name + ("_euler_thrust" if powered else "_euler_coast"),
        state_names=(*base.state_names, "yaw", "pitch", "roll"),
        state_groups=(*base.state_groups, ("attitude", angles)),
        linked_states=(*base.linked_states, ("attitude", "Attitude")),
        control_names=controls,
        control_groups=groups,
    )


CARTESIAN_MASS = _with_mass(CARTESIAN)
CARTESIAN_MASS_THRUST = _with_vector_thrust(CARTESIAN_MASS)
CARTESIAN_MASS_FIXED_THRUST = _with_fixed_thrust(CARTESIAN_MASS)
CARTESIAN_MASS_EULER_THRUST = _with_euler_rates(CARTESIAN_MASS, powered=True)
CARTESIAN_MASS_EULER_COAST = _with_euler_rates(CARTESIAN_MASS, powered=False)

COUPLED_RELATIVE_ECI_MASS = _with_mass(COUPLED_RELATIVE_ECI)
COUPLED_RELATIVE_ECI_MASS_THRUST = _with_vector_thrust(COUPLED_RELATIVE_ECI_MASS)
COUPLED_RELATIVE_ECI_MASS_FIXED_THRUST = _with_fixed_thrust(COUPLED_RELATIVE_ECI_MASS)
COUPLED_RELATIVE_ECI_MASS_EULER_THRUST = _with_euler_rates(COUPLED_RELATIVE_ECI_MASS, powered=True)
COUPLED_RELATIVE_ECI_MASS_EULER_COAST = _with_euler_rates(COUPLED_RELATIVE_ECI_MASS, powered=False)
