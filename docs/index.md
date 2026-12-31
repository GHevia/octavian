---
title: Home
template: home.html
hide: [navigation, toc]
---

```python
from math import sqrt
from octavian import state, two_burn_rendezvous

mu = 3.986004418e14
r1, r2 = 7_000e3, 12_000e3
start = state([r1, 0, 0], [0, sqrt(mu / r1), 0])
end = state([-r2, 0, 0], [0, -sqrt(mu / r2), 0])

mission = two_burn_rendezvous(
    start, end, mu_m3ps2=mu,
    tf_bounds_s=(3000, 7000), nrevs_to_try=(0,),
)
print(mission.solve().summary())
```
