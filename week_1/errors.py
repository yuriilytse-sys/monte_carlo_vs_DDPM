import numpy as np
import emcee


def tau_int(x, c=5.0):
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    n = len(x)
    var = np.mean(x*x)

    tau = 1.0
    for t in range(1, n):
        rho = np.mean(x[:n - t]*x[t:])/var
        tau += 2*rho
        if t >= c*tau:
            break
    return tau


def tau_emcee(x, c=5):
    return float(emcee.autocorr.integrated_time(x, c=c, quiet=True)[0])


def block_err(x, f, n_blocks=20):
    blocks = np.array_split(np.asarray(x), n_blocks)
    values = np.array([f(b) for b in blocks])
    return values.std(ddof=1)/np.sqrt(n_blocks)
