"""Select frame-aware plots for the public Solution.viz() interface."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from . import matplotlib, plotly

if TYPE_CHECKING:
    from ..result import RendezvousResult
    from ..solution import Solution


@dataclass(slots=True)
class SolutionPlots:
    """Plot a solution with either the interactive or the static backend."""

    solution: Solution

    def _require_result(self) -> RendezvousResult:
        if self.solution.result is None:
            raise RuntimeError("No result to visualize")
        return self.solution.result

    def propulsion_figure(self, *, title: str = "Propulsion histories"):
        """Plot solved throttle, thrust, mass, propellant, and acceleration."""
        return plotly.propulsion_history_figure(
            self.solution.phase_propulsion_histories, title=title
        )

    def save_propulsion_html(
        self, out_html: str | Path, *, title: str = "Propulsion histories"
    ) -> None:
        """Save an interactive propulsion time-history figure."""
        self.propulsion_figure(title=title).write_html(str(out_html), include_plotlyjs="cdn")

    def save_html(
        self,
        out_html: str,
        *,
        title: str = "trajectory",
        color_by: str = "phase",
        firing_threshold: float = 0.001,
    ) -> None:
        """Save a frame-aware trajectory plot.

        ``color_by="throttle"`` adds a 0–1 colorbar; ``"firing"``
        distinguishes firing/coasting using ``firing_threshold``.
        Both options use solved thrust histories in inertial/RIC views.

        Relative results use RIC axes and a chief marker, rotating
        CR3BP results show both primaries and Lagrange points, and
        inertial results retain the Earth-centered trajectory view.
        """
        result = self._require_result()
        frame = self.solution.frame
        phase_segments = result.info.get("phase_segments")
        if frame is not None and frame.kind == "relative":
            plotly.save_relative_trajectory_html(
                result.traj,
                out_html,
                maneuvers=result.maneuvers,
                phase_segments=phase_segments,
                thrust_histories=self.solution.phase_thrust_trajectories,
                color_by=color_by,
                firing_threshold=firing_threshold,
                title=title,
            )
            return
        if frame is not None and frame.kind == "rotating":
            if color_by != "phase":
                raise ValueError("Thrust coloring is available for inertial and relative results.")
            system = self.solution.cr3bp_system
            if system is None:
                raise RuntimeError("Rotating-frame visualization requires CR3BP system metadata")
            plotly.save_cr3bp_trajectory_html(
                result.traj,
                out_html,
                system=system,
                dimensional=self.solution.cr3bp_dimensional is not False,
                title=title,
            )
            return
        plotly.save_trajectory_html(
            result.traj,
            out_html,
            maneuvers=result.maneuvers,
            phase_segments=phase_segments,
            thrust_histories=self.solution.phase_thrust_trajectories,
            color_by=color_by,
            firing_threshold=firing_threshold,
            title=title,
        )

    def figure(
        self,
        *,
        title: str = "trajectory",
        projection: str = "3d",
    ):
        """Return a frame-aware Matplotlib trajectory figure.

        Use ``projection="xy"``, ``"xz"``, or ``"yz"`` for a 2D
        view; the default ``"3d"`` retains all position axes.
        """
        result = self._require_result()
        frame = self.solution.frame
        phase_segments = result.info.get("phase_segments")
        if frame is not None and frame.kind == "relative":
            return matplotlib.relative_trajectory_figure(
                result.traj,
                maneuvers=result.maneuvers,
                phase_segments=phase_segments,
                title=title,
                projection=projection,
            )
        if frame is not None and frame.kind == "rotating":
            system = self.solution.cr3bp_system
            if system is None:
                raise RuntimeError("Rotating-frame visualization requires CR3BP system metadata")
            return matplotlib.cr3bp_trajectory_figure(
                result.traj,
                system=system,
                dimensional=self.solution.cr3bp_dimensional is not False,
                title=title,
                projection=projection,
            )
        return matplotlib.trajectory_figure(
            result.traj,
            maneuvers=result.maneuvers,
            phase_segments=phase_segments,
            title=title,
            projection=projection,
        )

    def save_image(
        self,
        out_image: str | Path,
        *,
        title: str = "trajectory",
        projection: str = "3d",
        dpi: int = 160,
    ) -> None:
        """Save a frame-aware Matplotlib trajectory as PNG or JPEG."""
        matplotlib.save_figure_image(
            self.figure(title=title, projection=projection),
            out_image,
            dpi=dpi,
        )

    def show(
        self,
        *,
        title: str = "trajectory",
        projection: str = "3d",
    ):
        """Open a frame-aware trajectory using the Matplotlib GUI backend."""
        return matplotlib.show_figure(self.figure(title=title, projection=projection))

    def save_relative_html(
        self,
        out_html: str,
        *,
        title: str = "relative trajectory",
        chief_radius_m: float = 0.0,
    ) -> None:
        """Save the result explicitly as a chief-centered RIC plot."""
        result = self._require_result()
        plotly.save_relative_trajectory_html(
            result.traj,
            out_html,
            maneuvers=result.maneuvers,
            phase_segments=result.info.get("phase_segments"),
            title=title,
            chief_radius_m=chief_radius_m,
        )

    def save_diagnostics_html(
        self,
        out_html: str,
        *,
        title: str = "trajectory diagnostics",
    ) -> None:
        """Save frame-aware state and geometry values over time."""
        result = self._require_result()
        frame = self.solution.frame
        plotly.save_trajectory_diagnostics_html(
            result.traj,
            out_html,
            frame_kind=(frame.kind if frame is not None else "inertial"),
            mu_m3ps2=result.info.get("mu_m3ps2"),
            solar_directions_ric=result.info.get("solar_directions_ric"),
            cr3bp_system=self.solution.cr3bp_system,
            cr3bp_dimensional=self.solution.cr3bp_dimensional is not False,
            title=title,
        )

    def diagnostics_figure(
        self,
        *,
        title: str = "trajectory diagnostics",
    ):
        """Return frame-aware Matplotlib state and geometry panels."""
        result = self._require_result()
        frame = self.solution.frame
        return matplotlib.trajectory_diagnostics_figure(
            result.traj,
            frame_kind=(frame.kind if frame is not None else "inertial"),
            mu_m3ps2=result.info.get("mu_m3ps2"),
            solar_directions_ric=result.info.get("solar_directions_ric"),
            cr3bp_system=self.solution.cr3bp_system,
            cr3bp_dimensional=self.solution.cr3bp_dimensional is not False,
            title=title,
        )

    def save_diagnostics_image(
        self,
        out_image: str | Path,
        *,
        title: str = "trajectory diagnostics",
        dpi: int = 160,
    ) -> None:
        """Save frame-aware Matplotlib diagnostics as PNG or JPEG."""
        matplotlib.save_figure_image(
            self.diagnostics_figure(title=title),
            out_image,
            dpi=dpi,
        )

    def show_diagnostics(
        self,
        *,
        title: str = "trajectory diagnostics",
    ):
        """Open frame-aware diagnostics using the Matplotlib GUI backend."""
        return matplotlib.show_figure(self.diagnostics_figure(title=title))
