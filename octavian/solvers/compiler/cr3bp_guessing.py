"""Build sequential synodic guesses in canonical or dimensional units."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from ...cislunar import CR3BPSystem, cr3bp_hermite_guess, propagate_cr3bp
from ...phase import Phase
from ...specs import BoundaryState
from .. import constraint_compiler


def build_cr3bp_guesses(
    phases: Sequence[Phase],
    *,
    abs_bounds: Sequence[tuple[float, float] | None],
    nsegs_first: int,
    nsegs_later: int,
    system: CR3BPSystem,
    dimensional: bool,
) -> tuple[
    dict[int, list[np.ndarray]],
    dict[int, dict[str, float | int | bool | str]],
]:
    """Build sequential synodic guesses in the phase's selected units."""
    guesses: dict[int, list[np.ndarray]] = {}
    info: dict[int, dict[str, float | int | bool | str]] = {}
    previous_terminal = None
    previous_time = 0.0
    for index, phase in enumerate(phases):
        initial_state = (
            constraint_compiler.state_boundary_value(
                constraint_compiler.get_state_constraint(phase, "Front")
            )
            or phase.initial_state
            or previous_terminal
        )
        if initial_state is None:
            raise ValueError(
                f"CR3BP phase {phase.name!r} requires an initial state or linked predecessor"
            )
        final_state = phase.final_state or constraint_compiler.state_boundary_value(
            constraint_compiler.get_state_constraint(phase, "Back")
        )
        bounds = abs_bounds[index]
        if bounds is None:
            raise ValueError(f"CR3BP phase {phase.name!r} requires tof_bounds_s")
        minimum_end = max(float(bounds[0]), previous_time + 0.1)
        maximum_end = float(bounds[1])
        if maximum_end <= minimum_end:
            raise ValueError(f"CR3BP phase {phase.name!r} has invalid time bounds")
        end_time = 0.5 * (minimum_end + maximum_end)
        nsegs = int(nsegs_first if index == 0 else nsegs_later)
        if final_state is None:
            times = np.linspace(previous_time, end_time, nsegs + 1)
            phase_guess = [
                row
                for row in propagate_cr3bp(
                    initial_state,
                    times,
                    system=system,
                    dimensional=dimensional,
                )
            ]
            kind = "cr3bp_propagated"
        else:
            phase_guess = cr3bp_hermite_guess(
                initial_state,
                final_state,
                t0_s=previous_time,
                tf_s=end_time,
                npts=nsegs + 1,
            )
            kind = "cr3bp_hermite"
        guesses[index] = phase_guess
        info[index] = {
            "guess_kind": kind,
            "seed_duration": end_time - previous_time,
            "seed_time_unit": "s" if dimensional else "TU",
            "seed_samples": nsegs + 1,
            "cr3bp_dimensional": dimensional,
        }
        terminal = np.asarray(phase_guess[-1], dtype=float)
        previous_terminal = BoundaryState(terminal[0:3], terminal[3:6])
        previous_time = float(terminal[6])
    return guesses, info
