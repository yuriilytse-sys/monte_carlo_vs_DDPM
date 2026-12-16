import time
import numpy as np
import matplotlib.pyplot as plt
from week_1.errors import tau_int, block_err


L = 16
V = L*L
LAM = 0.022

i, j = np.indices((L, L))
checker = (i + j) % 2


def sweep(phi, kappa, delta, rng, lam=LAM):
    accepted = 0
    for parity in (0, 1):
        h = np.roll(phi, 1, 0) + np.roll(phi, -1, 0) + np.roll(phi, 1, 1) + np.roll(phi, -1, 1)
        new = phi + delta*rng.standard_normal(phi.shape)
        dS = (new**2 - phi**2
              + lam*((new**2 - 1)**2 - (phi**2 - 1)**2)
              - 2*kappa*(new - phi)*h)
        accept = (rng.random(phi.shape) < np.exp(-dS)) & (checker == parity)
        phi[accept] = new[accept]
        accepted += accept.sum()
    return accepted/V


def tune_delta(kappa, rng, delta=1.0, target=0.5, rounds=20, n=200):
    phi = np.zeros((L, L))
    for _ in range(rounds):
        acc = np.mean([sweep(phi, kappa, delta, rng) for _ in range(n)])
        delta *= np.clip(acc/target, 0.5, 2.0)
    return delta


def run(kappa, delta, n_burn, n_meas, rng, save_every=0):
    phi = np.zeros((L, L))
    for _ in range(n_burn):
        sweep(phi, kappa, delta, rng)

    m = np.empty(n_meas)
    configs = []
    acc = 0.0
    for n in range(n_meas):
        acc += sweep(phi, kappa, delta, rng)
        m[n] = phi.mean()
        if save_every and n % save_every == 0:
            configs.append(phi.astype(np.float32))
    return m, np.array(configs), acc/n_meas


def abs_m(m):
    return np.abs(m).mean()


def chi(m):
    return V*(np.mean(m**2) - np.abs(m).mean()**2)


def binder(m):
    return 1 - np.mean(m**4)/(3*np.mean(m**2)**2)


OBSERVABLES = dict(abs_m=abs_m, chi=chi, U4=binder)


def observables(m, n_blocks=20):
    out = {}
    for name, f in OBSERVABLES.items():
        out[name] = f(m)
        out[name + "_err"] = block_err(m, f, n_blocks)
    tau = tau_int(np.abs(m))
    out["tau"] = tau
    out["n_over_tau"] = len(m)/tau
    return out


def scan(n_burn=2000, n_meas=50000, seed=0):
    rng = np.random.default_rng(seed)
    kappas = np.round(np.arange(0.25, 0.2901, 0.0025), 4)
    rows = []
    deltas = []
    for kappa in kappas:
        delta = tune_delta(kappa, rng)
        m, _, acc = run(kappa, delta, n_burn, n_meas, rng)
        obs = observables(m)
        obs["acc"] = acc
        rows.append(obs)
        deltas.append(delta)

    data = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    k = np.argmax(data["chi"])
    kappa_star = kappas[k]
    np.savez("out/phi_scan.npz", kappa=kappas, delta=np.array(deltas), kappa_star=kappa_star, L=L, lam=LAM, n_burn=n_burn, n_meas=n_meas, seed=seed, **data)


def plot_scan():
    d = np.load("out/phi_scan.npz")
    kappa = d["kappa"]

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    axes[0].errorbar(kappa, d["abs_m"], yerr=d["abs_m_err"], fmt="o-", ms=4)
    axes[0].set_ylabel(r"$\langle |m| \rangle$")
    axes[1].errorbar(kappa, d["chi"], yerr=d["chi_err"], fmt="o-", ms=4)
    axes[1].set_ylabel(r"$\chi$")
    axes[2].errorbar(kappa, d["U4"], yerr=d["U4_err"], fmt="o-", ms=4)
    axes[2].set_ylabel(r"$U_4$")
    for ax in axes:
        ax.axvline(float(d["kappa_star"]), color="gray", ls=":", label=r"$\kappa^*$")
        ax.set_xlabel(r"$\kappa$")
        ax.legend()
    fig.tight_layout()
    fig.savefig("out/fig_phi_scan.png", dpi=120)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(kappa, d["tau"], "o-", ms=4)
    ax.axvline(float(d["kappa_star"]), color="gray", ls=":", label=r"$\kappa^*$")
    ax.set_xlabel(r"$\kappa$"); ax.set_ylabel(r"$\tau_{int}(|m|)$, sweeps"); ax.legend()
    fig.tight_layout()
    fig.savefig("out/fig_phi_tau.png", dpi=120)


def burn_in(n=3000, seed=5):
    d = np.load("out/phi_scan.npz")
    kappa = float(d["kappa_star"])
    delta = float(d["delta"][np.argmin(np.abs(d["kappa"] - kappa))])
    rng = np.random.default_rng(seed)

    fig, ax = plt.subplots(figsize=(6, 4))
    for name, phi in [("start: all zero", np.zeros((L, L))), ("start: all +1.2", np.full((L, L), 1.2))]:
        m = np.empty(n)
        for k in range(n):
            sweep(phi, kappa, delta, rng)
            m[k] = phi.mean()
        ax.plot(m, lw=0.7, label=name)
    ax.set_xlabel("sweep"); ax.set_ylabel("m")
    ax.set_title(f"burn-in at $\\kappa^*$ = {kappa}, $\\delta$ = {delta:.2f}")
    ax.legend()
    fig.tight_layout(); fig.savefig("out/fig_phi_burnin.png", dpi=120)


def make_datasets(n_train=10000, ref_factor=4, n_burn=5000, n_tau=50000, seed=1):
    d = np.load("out/phi_scan.npz")
    kappa = float(d["kappa_star"])
    k = np.argmin(np.abs(d["kappa"] - kappa))
    delta = float(d["delta"][k])

    rng = np.random.default_rng(seed)
    t0 = time.time()
    m, _, _ = run(kappa, delta, n_burn, n_tau, rng)
    t_sweep = (time.time() - t0)/(n_burn + n_tau)
    tau = tau_int(np.abs(m))
    every = max(1, int(np.ceil(2*tau)))

    t0 = time.time()
    m_train, train, _ = run(kappa, delta, n_burn, n_train*every, rng, save_every=every)
    t_train_data = time.time() - t0

    rng_ref = np.random.default_rng(seed + 1000)
    t0 = time.time()
    m_ref, ref, _ = run(kappa, delta, n_burn, ref_factor*n_train*every, rng_ref, save_every=every)
    t_ref = time.time() - t0

    np.savez("out/train_set.npz", configs=train, m=m_train, kappa=kappa, delta=delta, tau=tau, every=every, 
             t_data=t_train_data, t_sweep=t_sweep, seed=seed)
    np.savez("out/reference.npz", configs=ref, m=m_ref, kappa=kappa, delta=delta, tau=tau, every=every, t_ref=t_ref, 
             t_sweep=t_sweep, seed=seed + 1000)


if __name__ == "__main__":
    scan()
    plot_scan()
    burn_in()
    make_datasets()
