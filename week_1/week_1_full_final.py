import numpy as np
import matplotlib.pyplot as plt
from week_1.sweep import sweep


L = 16
V = L*L
TC = 2/np.log(1 + np.sqrt(2))


def energy(s):
    return -np.sum(s*(np.roll(s, 1, 0) + np.roll(s, 1, 1)))


def run(T, n_burn, n_meas, rng, start="up"):
    beta = 1.0/T


    if start == "up":
        s = np.ones((L, L), dtype=int)
    else:
        s = rng.choice([-1, 1], size=(L, L))

    for _ in range(n_burn):
        sweep(s, beta, rng)

    m = np.empty(n_meas)
    e = np.empty(n_meas)
    for n in range(n_meas):
        sweep(s, beta, rng)
        m[n] = s.mean()
        e[n] = energy(s)/V
    return m, e


def onsager_M(T):
    T = np.asarray(T, dtype=float)
    out = np.zeros_like(T)
    below = T < TC
    out[below] = np.clip(1 - np.sinh(2/T[below])**(-4), 0, None)**0.125
    return out


def tau_int(x, c=5.0):
    x = np.asarray(x, dtype=float)
    x = x - x.mean()
    n = len(x)
    var = np.mean(x*x)

    tau = 1.0
    for t in range(1, n):
        rho = np.mean(x[:n - t]* x[t:])/var
        tau += 2*rho
        if t >= c*tau:
            break
    return tau


def observables(m, e, T):
    abs_m = np.abs(m).mean()

    chi = V/T*(np.mean(m**2) - abs_m**2)
    U4 = 1 - np.mean(m**4)/(3*np.mean(m**2)**2)

    tau = tau_int(np.abs(m))
    n_eff = len(m)/tau
    abs_m_err = np.abs(m).std()/np.sqrt(n_eff)

    return dict(abs_m=abs_m, abs_m_err=abs_m_err, chi=chi, U4=U4, E=e.mean(), tau=tau, n_over_tau=len(m)/tau)


def scan(n_burn=2000, n_meas=20000, n_meas_n=100000, seed=0):
    coarse = np.arange(1.5, 3.51, 0.1)
    fine = np.arange(2.10, 2.50, 0.025)

    rng = np.random.default_rng(seed)
    Ts = np.unique(np.round(np.concatenate([coarse, fine, [TC]]), 4))
    rows = []
    for T in Ts:
        n = n_meas_n if abs(T - TC) < 0.3 else n_meas
        m, e = run(T, n_burn, n, rng)
        obs = observables(m, e, T)
        rows.append(obs)

    data = {k: np.array([r[k] for r in rows]) for k in rows[0]}
    np.savez("temperature_scan.npz", T=Ts, L=L, n_burn=n_burn, n_meas=n_meas, n_meas_n=n_meas_n, seed=seed, **data)
    plot()


def plot():
    d = np.load("temperature_scan.npz")
    T = d["T"]
    Tfine = np.append(TC - np.geomspace(1.0, 1e-9, 400), TC)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.errorbar(T, d["abs_m"], yerr=d["abs_m_err"], fmt="o", ms=4, label=f"metfopolis, L = {L}")
    ax.plot(Tfine, onsager_M(Tfine), "k-", label="Onsager")
    ax.axvline(TC, color="gray", ls=":", label="$T_c$")
    ax.set_xlabel("T"); ax.set_ylabel(r"$\langle |m| \rangle$"); ax.legend()
    fig.tight_layout(); fig.savefig("fig_abs_m.png", dpi=120)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(T, d["chi"], "o-", ms=4)
    ax.axvline(TC, color="gray", ls=":", label="$T_c$")
    k = np.argmax(d["chi"])
    ax.set_title(f"max χ at T = {T[k]:.3f}")
    ax.set_xlabel("T"); ax.set_ylabel(r"$\chi$"); ax.legend()
    fig.tight_layout(); fig.savefig("fig_chi.png", dpi=120)

    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(T, d["tau"], "o-", ms=4)
    ax.axvline(TC, color="gray", ls=":", label="$T_c$")
    ax.set_xlabel("T"); ax.set_ylabel(r"$\tau_{int}(|m|)$, sweeps"); ax.legend()
    fig.tight_layout(); fig.savefig("fig_tau.png", dpi=120)

if __name__ == "__main__":
    scan()