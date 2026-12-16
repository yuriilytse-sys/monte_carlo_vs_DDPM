import numpy as np

L = 16


def sweep(s, beta, rng):
    i, j = np.indices(s.shape)
    checker = (i + j) % 2
    for parity in (0, 1):
        h = (np.roll(s, 1, 0) + np.roll(s, -1, 0) + np.roll(s, 1, 1) + np.roll(s, -1, 1))
        dE = 2 * s * h
        accept = rng.random(s.shape) < np.exp(-beta * dE)
        s[(checker == parity) & accept] *= -1
