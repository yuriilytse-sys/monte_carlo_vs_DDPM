import json
import numpy as np
import matplotlib.pyplot as plt
from week_1.errors import tau_int, tau_emcee, block_err
from week_1.week_1_full_final import TC, onsager_M
from week_2.phi import OBSERVABLES, LAM, L


KAPPA_C_LIT = 0.2705
LABELS = dict(abs_m=r"$\langle |m| \rangle$", chi=r"$\chi$", U4=r"$U_4$")


def magnetization(configs):
    return configs.reshape(len(configs), -1).mean(1)


def measure(m, n_blocks=20):
    out = {}
    for name, f in OBSERVABLES.items():
        out[name] = float(f(m))
        out[name + "_err"] = float(block_err(m, f, n_blocks))
    return out


def bias(gen, ref):
    return {k: float((gen[k] - ref[k])/np.sqrt(gen[k + "_err"]**2 + ref[k + "_err"]**2)) for k in OBSERVABLES}


def peaks(m, bins):
    h, _ = np.histogram(m, bins=bins, density=True)
    half = len(h)//2
    return dict(frac_pos=float((m > 0).mean()), peak_neg=float(h[:half].max()), peak_pos=float(h[half:].max()))


def budget(tau, t_sweep, t_data, t_train, t_gen):
    t_mc = tau*t_sweep
    if t_mc <= t_gen:
        return t_mc, None
    return t_mc, (t_data + t_train)/(t_mc - t_gen)


def window_end(gen, ref, n_gen):
    out = {}
    for k in OBSERVABLES:
        sigma1 = gen[k + "_err"]*np.sqrt(n_gen)
        out[k] = float((sigma1/abs(gen[k] - ref[k]))**2)
    return out


def ising_summary():
    d = np.load("out/temperature_scan.npz")
    T = d["T"]
    k_c = np.argmin(np.abs(T - TC))
    low = T <= 2.0
    z = np.load("out/tau_vs_L.npz")
    return dict(
        tau_at_Tc_vs_L=dict(L=z["L"].tolist(), tau=z["tau"].tolist(), z=float(z["z"]), z_literature=2.17,
                            z_local=(np.diff(np.log(z["tau"]))/np.diff(np.log(z["L"]))).tolist(),
                            n_meas=int(z["n_meas"]), seed=int(z["seed"])),
        L=int(d["L"]), seed=int(d["seed"]),
        E_at_Tc=float(d["E"][k_c]), E_exact_Tc=float(-np.sqrt(2)),
        T_chi_max=float(T[np.argmax(d["chi"])]), chi_max=float(d["chi"].max()),
        T_tau_max=float(T[np.argmax(d["tau"])]), tau_max=float(d["tau"].max()),
        max_dev_from_onsager_T_le_2=float(np.max(np.abs(d["abs_m"][low] - onsager_M(T[low])))),
    )


def phi_summary():
    d = np.load("out/phi_scan.npz")
    k = int(np.argmax(d["chi"]))
    return dict(
        L=L, lam=LAM, seed=int(d["seed"]), n_meas=int(d["n_meas"]),
        kappa_star=float(d["kappa_star"]), kappa_c_literature=KAPPA_C_LIT,
        delta_star=float(d["delta"][k]), acc_star=float(d["acc"][k]), tau_star=float(d["tau"][k]),
        chi_max=float(d["chi"][k]), chi_max_err=float(d["chi_err"][k]),
        U4_star=float(d["U4"][k]), U4_star_err=float(d["U4_err"][k]),
    )


def compare():
    train = np.load("out/train_set.npz")
    ref = np.load("out/reference.npz")
    gen = np.load("out/ddpm_samples.npz")
    tr = np.load("out/ddpm_train.npz")
    cpu = np.load("out/ddpm_cpu.npz")

    m_ref = magnetization(ref["configs"])
    m_gen = magnetization(gen["configs"])
    obs_ref = measure(m_ref)
    obs_gen = measure(m_gen)
    b = bias(obs_gen, obs_ref)

    mmax = max(np.abs(m_ref).max(), np.abs(m_gen).max())
    bins = np.linspace(-mmax, mmax, 61)

    tau = tau_int(np.abs(train["m"]))
    t_sweep = float(train["t_sweep"])
    t_data = float(train["t_data"])
    t_train = float(tr["t_train"])
    t_gen = float(gen["t_gen"])
    t_mc, n_star = budget(tau, t_sweep, t_data, t_train, t_gen)
    n_end = window_end(obs_gen, obs_ref, len(m_gen))
    n_end_all = min(n_end.values())
    t_gen_cpu = float(cpu["t_gen"])
    t_train_cpu = float(cpu["t_step"])*int(tr["n_steps"])
    _, n_star_cpu = budget(tau, t_sweep, t_data, t_train_cpu, t_gen_cpu)

    res = dict(
        ising=ising_summary(),
        phi4=phi_summary(),
        datasets=dict(
            kappa=float(train["kappa"]), delta=float(train["delta"]),
            n_train=len(train["configs"]), n_ref=len(m_ref), every=int(train["every"]),
            tau_short_run=float(train["tau"]), seed_train=int(train["seed"]), seed_ref=int(ref["seed"]),
            t_data=t_data, t_ref=float(ref["t_ref"]), t_sweep=t_sweep,
        ),
        ddpm=dict(
            device=str(tr["device"]), n_steps=int(tr["n_steps"]), batch=int(tr["batch"]), lr=float(tr["lr"]),
            seed_train=int(tr["seed"]), final_loss=float(tr["losses"][-1000:].mean()), t_train=t_train,
            n_gen=len(m_gen), seed_gen=int(gen["seed"]), t_gen=t_gen,
        ),
        observables=dict(reference=obs_ref, ddpm=obs_gen, bias=b),
        m_histogram=dict(reference=peaks(m_ref, bins), ddpm=peaks(m_gen, bins)),
        budget=dict(
            tau_int=tau, tau_int_emcee=tau_emcee(np.abs(train["m"])), tau_chain_length=len(train["m"]), t_indep_mc=t_mc, t_gen=t_gen,
            t_data=t_data, t_train=t_train, n_star=n_star,
            n_end=n_end, n_end_all=n_end_all,
            window_exists=bool(n_star is not None and n_end_all > n_star),
            note=f"Metropolis: one CPU thread (numpy); DDPM training and generation on {tr['device']}",
        ),
        budget_cpu=dict(
            threads=int(cpu["threads"]), t_gen=t_gen_cpu, t_step=float(cpu["t_step"]),
            t_train_estimated=t_train_cpu, t_indep_mc=t_mc, n_star=n_star_cpu,
            note="DDPM on the same CPU with the same number of threads as Metropolis; training time = time per step x n_steps",
        ),
    )
    with open("out/results.json", "w") as fh:
        json.dump(res, fh, indent=2, default=float)
    plot(m_ref, m_gen, bins, obs_ref, obs_gen, b, res["budget"], res["budget_cpu"])
    return res


def plot(m_ref, m_gen, bins, obs_ref, obs_gen, b, bud, cpu):
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.hist(m_ref, bins=bins, density=True, histtype="step", lw=1.5, label=f"reference (Metropolis), N = {len(m_ref)}")
    ax.hist(m_gen, bins=bins, density=True, histtype="step", lw=1.5, label=f"DDPM, N = {len(m_gen)}")
    ax.set_xlabel("m"); ax.set_ylabel("density"); ax.legend()
    fig.tight_layout(); fig.savefig("out/fig_m_hist.png", dpi=120)

    names = list(OBSERVABLES)
    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8))
    for ax, k in zip(axes, names):
        ax.errorbar([0, 1], [obs_ref[k], obs_gen[k]], yerr=[obs_ref[k + "_err"], obs_gen[k + "_err"]], fmt="o", capsize=4)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["reference", "DDPM"]); ax.set_xlim(-0.5, 1.5)
        ax.set_title(LABELS[k])
    axes[3].bar(range(len(names)), [b[k] for k in names])
    axes[3].axhspan(-2, 2, color="gray", alpha=0.2, label=r"$|b| < 2$")
    axes[3].axhline(0, color="k", lw=0.8)
    axes[3].set_xticks(range(len(names))); axes[3].set_xticklabels([LABELS[k] for k in names])
    axes[3].set_title(r"bias $b_O$, eq. (11)"); axes[3].legend()
    fig.tight_layout(); fig.savefig("out/fig_bias.png", dpi=120)

    n = np.geomspace(10, 1e7, 200)
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.loglog(n, n*bud["t_indep_mc"], label="Metropolis")
    ax.loglog(n, bud["t_data"] + bud["t_train"] + n*bud["t_gen"], label="DDPM on GPU (data + training + generation)")
    ax.loglog(n, bud["t_data"] + cpu["t_train_estimated"] + n*cpu["t_gen"], label="DDPM on 1 CPU thread")
    if bud["n_star"] is not None:
        ax.axvline(bud["n_star"], color="gray", ls=":", label=f"$n^*$ (GPU) = {bud['n_star']:.0f}")
    ax.axvline(bud["n_end_all"], color="red", ls="--", label=f"bias = stat. error at n = {bud['n_end_all']:.0f}")
    ax.set_xlabel("independent configurations n"); ax.set_ylabel("time, s"); ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig("out/fig_budget.png", dpi=120)


if __name__ == "__main__":
    compare()
