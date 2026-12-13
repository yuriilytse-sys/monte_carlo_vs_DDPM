import numpy as np
import matplotlib.pyplot as plt
from week_1.sweep import sweep, L

rng = np.random.default_rng(42)
T = 2.269
beta = 1 / T
s = rng.choice([-1, 1], size=(L, L))

ms = []
for n in range(3000):
    sweep(s, beta, rng)
    ms.append(s.mean())

plt.plot(np.abs(ms))
plt.xlabel("sweep"); plt.ylabel("|m|")
plt.show()