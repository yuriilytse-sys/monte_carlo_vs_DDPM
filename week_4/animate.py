import numpy as np
import matplotlib.pyplot as plt
import torch
from matplotlib.animation import FuncAnimation, PillowWriter
from week_2.ddpm import load_model, beta, alpha, abar, T_STEPS, L
from week_2.phi import sweep


def ddpm_frames(every=5, seed=3):
    torch.manual_seed(seed)
    model, device = load_model()
    scale = float(np.load("out/ddpm_train.npz")["scale"])
    beta_d, alpha_d, abar_d = beta.to(device), alpha.to(device), abar.to(device)
    x = torch.randn(1, 1, L, L, device=device)
    frames, steps = [x[0, 0].cpu().numpy()*scale], [T_STEPS]
    with torch.no_grad():
        for t in reversed(range(T_STEPS)):
            e = model(x, torch.full((1,), t, device=device))
            x = (x - beta_d[t]/(1 - abar_d[t]).sqrt()*e)/alpha_d[t].sqrt()
            if t > 0:
                x = x + beta_d[t].sqrt()*torch.randn_like(x)
            if t % every == 0:
                frames.append(x[0, 0].cpu().numpy()*scale)
                steps.append(t)
    return frames, steps


def mc_frames(n_frames, every=1, seed=4):
    rng = np.random.default_rng(seed)
    ref = np.load("out/reference.npz")
    kappa, delta = float(ref["kappa"]), float(ref["delta"])
    phi = ref["configs"][0].astype(float)
    frames, sweeps = [phi.copy()], [0]
    for n in range(1, n_frames):
        for _ in range(every):
            sweep(phi, kappa, delta, rng)
        frames.append(phi.copy())
        sweeps.append(n*every)
    return frames, sweeps, kappa


def animate(fps=20):
    gen, steps = ddpm_frames()
    mc, sweeps, kappa = mc_frames(len(gen))
    vmax = np.percentile(np.abs(np.load("out/reference.npz")["configs"][:1000]), 99)

    fig, axes = plt.subplots(1, 2, figsize=(8, 4.3))
    im0 = axes[0].imshow(gen[0], cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    im1 = axes[1].imshow(mc[0], cmap="RdBu_r", vmin=-vmax, vmax=vmax)
    for ax in axes:
        ax.axis("off")

    def update(k):
        im0.set_data(gen[k])
        im1.set_data(mc[k])
        axes[0].set_title(f"DDPM reverse process, t = {steps[k]}")
        axes[1].set_title(f"Metropolis at $\\kappa^*$ = {kappa}, sweep {sweeps[k]}")
        return im0, im1

    anim = FuncAnimation(fig, update, frames=len(gen), interval=1000/fps)
    anim.save("out/demo.gif", writer=PillowWriter(fps=fps))
    plt.close(fig)


if __name__ == "__main__":
    animate()
