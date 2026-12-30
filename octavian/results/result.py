"""Shared solve result, summaries and persistence for both backends."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ..types import Maneuver

TrajArray = NDArray[np.float64]


@dataclass
class RendezvousResult:
    """Result returned by ASSET-backed transfer solvers.

    Attributes:
        converged: Whether the solve was feasible and reported constraints passed.
        traj: Dense trajectory array. For the current impulsive problems this is
            typically ``[x0..x5, t]`` where ``t`` is the phase time variable.
        maneuvers: Maneuver markers derived from the solution.
        last_obj: Last objective value returned by ASSET.
        info: Free-form metadata (seed selection, bounds used, etc.).

    Both solver backends share this result type. It supports summaries and
    persistence without needing a live optimizer.
    """

    converged: bool
    traj: TrajArray
    maneuvers: list[Maneuver] = field(default_factory=list)
    last_obj: float = float("nan")
    info: dict[str, Any] = field(default_factory=dict)
    asset_phases: tuple[Any, ...] = field(default=(), repr=False, compare=False)
    asset_odes: tuple[Any, ...] = field(default=(), repr=False, compare=False)

    @property
    def optimality_converged(self) -> bool:
        """Whether the objective optimization fully converged before recovery."""
        return bool(self.info.get("solve_report", {}).get("optimality_converged", False))

    def tf_s(self) -> float:
        """Return the final trajectory time.

        Returns:
            The last sample in seconds, or in TU for a canonical CR3BP solve.
            The ``_s`` suffix is retained for API compatibility.
        """
        if self.traj.size == 0:
            return float("nan")
        return float(self.traj[-1, -1])

    def total_dv_mps(self) -> float:
        """Sum impulsive maneuver magnitudes, excluding powered-phase equivalent delta-v.

        Returns:
            The sum in m/s, or in VU for a canonical CR3BP solve. Returns
            ``0.0`` when no maneuvers are stored. The ``_mps`` suffix is
            retained for API compatibility.
        """
        if not self.maneuvers:
            return 0.0
        return float(sum(np.linalg.norm(m.dv_mps) for m in self.maneuvers))

    def summary(self) -> str:
        """Build a compact human-readable summary of the result.

        Returns:
            A multiline summary string containing convergence status, timing,
            delta-v, and selected metadata.
        """
        lines: list[str] = []
        status = "CONVERGED" if self.converged else "NOT CONVERGED"
        report = self.info.get("solve_report")
        if report is not None and self.converged:
            status = "OPTIMALITY CONVERGED" if self.optimality_converged else "FEASIBLE"
        cr3bp_metadata = self.info.get("cr3bp_system")
        canonical_cr3bp = (
            isinstance(cr3bp_metadata, dict) and cr3bp_metadata.get("dimensional") is False
        )
        time_unit = "TU" if canonical_cr3bp else "s"
        velocity_unit = "VU" if canonical_cr3bp else "m/s"
        lines.append(f"Octavian result: {status}")
        if report is not None:
            lines.append(
                "  solver stages: "
                + ", ".join(f"{stage['stage']}={stage['flag']}" for stage in report["stages"])
            )
        if not self.converged and self.info.get("optimizer_converged") is True:
            lines.append("  reported constraint validation: FAILED")
        lines.append(f"  tf: {self.tf_s():.3f} {time_unit}")
        powered = self.info.get("powered_phases", [])
        if not powered:
            lines.append(f"  total dv: {self.total_dv_mps():.6f} {velocity_unit}")
        elif self.maneuvers:
            lines.append(f"  impulsive dv: {self.total_dv_mps():.6f} {velocity_unit}")

        # Keep discrete velocity jumps separate from rocket-equation equivalents.
        for kind, label in (("low_thrust", "low-thrust"), ("chemical_burn", "chemical")):
            phases = [phase for phase in powered if phase.get("kind") == kind]
            if phases:
                equivalent_dv = sum(phase["equivalent_dv_mps"] for phase in phases)
                propellant = sum(phase["propellant_used_kg"] for phase in phases)
                lines.append(f"  {label} equivalent dv: {equivalent_dv:.6f} m/s")
                lines.append(f"  {label} propellant used: {propellant:.6f} kg")
        if np.isfinite(self.last_obj):
            lines.append(f"  last objective: {self.last_obj:.6g}")
        if self.maneuvers:
            lines.append("  maneuvers:")
            for m in self.maneuvers:
                dv = float(np.linalg.norm(m.dv_mps))
                lines.append(
                    f"    - {m.name}: t={m.t_s:.3f} {time_unit} | |dv|={dv:.6f} {velocity_unit}"
                )
        constraint_report = self.info.get("constraint_report", [])
        if constraint_report:
            lines.append("  constraints:")
            for row in constraint_report:
                if not isinstance(row, dict):
                    continue
                lines.append(
                    "    - "
                    f"{row.get('phase', '?')} {row.get('where', '?')} {row.get('constraint', '?')}: "
                    f"target={float(row.get('target', float('nan'))):.6g} "
                    f"actual={float(row.get('actual', float('nan'))):.6g} "
                    f"ok={bool(row.get('satisfied', False))}"
                )
        # show a couple of useful info keys, without dumping everything
        for k in ("seed", "nrev", "precoast_t1_s", "study_index"):
            if k in self.info:
                lines.append(f"  {k}: {self.info[k]!r}")
        return "\n".join(lines)

    def to_npz(self, path: str | Path) -> None:
        """Save this result to a compressed ``.npz`` file.

        Args:
            path: Output file path.

        Notes:
            The archive stores the trajectory, convergence flag, objective
            value, maneuver fields, and JSON-serialized ``info`` metadata.
        """

        p = Path(path)
        r = (
            np.asarray([m.r_m for m in self.maneuvers], dtype=float)
            if self.maneuvers
            else np.empty((0, 3), dtype=float)
        )
        dv = (
            np.asarray([m.dv_mps for m in self.maneuvers], dtype=float)
            if self.maneuvers
            else np.empty((0, 3), dtype=float)
        )
        t = (
            np.asarray([m.t_s for m in self.maneuvers], dtype=float)
            if self.maneuvers
            else np.empty((0,), dtype=float)
        )
        names = (
            np.asarray([m.name for m in self.maneuvers], dtype=object)
            if self.maneuvers
            else np.empty((0,), dtype=object)
        )
        info_json = json.dumps(self.info, ensure_ascii=False)
        np.savez_compressed(
            p,
            traj=np.asarray(self.traj, dtype=float),
            converged=np.asarray(int(bool(self.converged)), dtype=np.int8),
            last_obj=np.asarray(float(self.last_obj), dtype=float),
            maneuver_r_m=r,
            maneuver_dv_mps=dv,
            maneuver_t_s=t,
            maneuver_name=names,
            info_json=np.asarray(info_json, dtype=object),
        )

    @classmethod
    def from_npz(cls, path: str | Path) -> RendezvousResult:
        """Load a result from a compressed ``.npz`` file.

        Args:
            path: Trusted local archive previously written by :meth:`to_npz`.
                Legacy metadata uses Python pickle.

        Returns:
            The reconstructed result object.
        """

        p = Path(path)
        # Legacy archives contain object arrays for metadata and maneuver names.
        with np.load(p, allow_pickle=True) as data:
            traj = np.asarray(data["traj"], dtype=float)
            converged = bool(int(data["converged"]))
            last_obj = float(data["last_obj"])
            info_json = str(data["info_json"].item())
            info = json.loads(info_json) if info_json else {}
            r = np.asarray(data["maneuver_r_m"], dtype=float)
            dv = np.asarray(data["maneuver_dv_mps"], dtype=float)
            t = np.asarray(data["maneuver_t_s"], dtype=float)
            names = np.asarray(data["maneuver_name"], dtype=object)
        maneuvers = [
            Maneuver(r_m=r[i], t_s=float(t[i]), dv_mps=dv[i], name=str(names[i]))
            for i in range(len(t))
        ]
        return cls(
            converged=converged, traj=traj, maneuvers=maneuvers, last_obj=last_obj, info=info
        )

    def to_json(self, *, indent: int | None = None) -> str:
        """Serialize summary metadata to JSON.

        Args:
            indent: Optional indentation level passed to ``json.dumps``.

        Returns:
            A JSON string containing summary fields, maneuvers, and metadata.
        """

        obj = {
            "converged": bool(self.converged),
            "last_obj": float(self.last_obj),
            "tf_s": self.tf_s(),
            "total_dv_mps": self.total_dv_mps(),
            "maneuvers": [
                {
                    "name": m.name,
                    "t_s": float(m.t_s),
                    "r_m": [float(x) for x in m.r_m],
                    "dv_mps": [float(x) for x in m.dv_mps],
                }
                for m in self.maneuvers
            ],
            "info": self.info,
        }
        return json.dumps(obj, indent=indent, ensure_ascii=False)
