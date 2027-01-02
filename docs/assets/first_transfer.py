from math import sqrt

from octavian import state, two_burn_rendezvous
from octavian.viz.plotly import save_trajectory_html

# Earth gravity in m³/s² and orbit radii in metres.
mu = 3.986004418e14
r1, r2 = 7_000e3, 12_000e3

# The spacecraft starts and finishes on opposite sides of Earth.
start = state([r1, 0, 0], [0, sqrt(mu / r1), 0])
end = state([-r2, 0, 0], [0, -sqrt(mu / r2), 0])

# Allow the solver to choose a transfer time between 3,000 and 7,000 seconds.
mission = two_burn_rendezvous(
    start,
    end,
    mu_m3ps2=mu,
    tf_bounds_s=(3000, 7000),
    nrevs_to_try=(0,),
    nsegs=60,
    lambert_grid_size=60,
)

sol = mission.solve()
print(sol.summary())
if not sol.ok:
    raise RuntimeError("Check the solver summary before plotting.")

save_trajectory_html(
    sol.traj,
    "first_transfer.html",
    maneuvers=sol.result.maneuvers,
    title=mission.name,
)
print("Open first_transfer.html in your browser.")
