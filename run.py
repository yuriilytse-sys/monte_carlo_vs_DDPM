import os
import matplotlib
matplotlib.use("Agg")
from week_1 import week_1_full_final as ising
from week_2 import phi, ddpm
from week_3 import compare
from week_4 import animate


def missing(name):
    return not os.path.exists("out/" + name)


if __name__ == "__main__":
    os.makedirs("out", exist_ok=True)

    if missing("temperature_scan.npz"):
        ising.scan()
    ising.plot()
    if missing("tau_vs_L.npz"):
        ising.tau_vs_L()
    ising.plot_tau_L()

    if missing("phi_scan.npz"):
        phi.scan()
    phi.plot_scan()
    phi.burn_in()

    if missing("train_set.npz") or missing("reference.npz"):
        phi.make_datasets()

    if missing("ddpm.pt") or missing("ddpm_train.npz"):
        ddpm.train()
    if missing("ddpm_samples.npz"):
        ddpm.make_samples()
    if missing("ddpm_cpu.npz"):
        ddpm.time_cpu()
    ddpm.plot_all()

    res = compare.compare()
    animate.animate()

    b = res["observables"]["bias"]
    bud = res["budget"]
    print("bias b_O:", {k: round(v, 2) for k, v in b.items()})
    print("n* (GPU) =", bud["n_star"], " n* (1 CPU thread) =", res["budget_cpu"]["n_star"])
    print("bias reaches stat. error at n =", round(bud["n_end_all"]))
    print("figures, demo.gif and results.json are in out/")
