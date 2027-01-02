"""Compare Octavian's two-body positions with a saved Orekit trajectory."""

from pathlib import Path

import numpy as np

from octavian import EARTH, propagate, state

reference = Path(__file__).with_name("orekit-two-body.csv")
samples = np.loadtxt(reference, delimiter=",", skiprows=1)
times_s = samples[:, 0]
orekit_m = samples[:, 1:4]

initial = state([7_000_000, 0, 300_000], [0, 7_400, 1_000])
history = propagate.two_body(initial, times_s, mu_m3ps2=EARTH.mu_m3ps2)
errors_m = np.linalg.norm(history[:, :3] - orekit_m, axis=1)

print(f"Maximum position difference: {errors_m.max():.3e} m")
if not np.all(errors_m <= 1e-3):
    raise SystemExit("Position difference exceeds the 1 mm tolerance.")
