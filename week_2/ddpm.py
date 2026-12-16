import argparse
import time
import numpy as np
import matplotlib.pyplot as plt
import torch
import torch.nn as nn


L = 16
T_STEPS = 1000
beta = torch.linspace(1e-4, 0.02, T_STEPS)
alpha = 1 - beta
abar = torch.cumprod(alpha, dim=0)

torch.backends.cudnn.benchmark = True
torch.backends.cuda.matmul.allow_tf32 = True
torch.backends.cudnn.allow_tf32 = True


def get_device(name="auto"):
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if name == "cuda" and not torch.cuda.is_available():
        raise SystemExit("--device cuda: CUDA is not available (is the CUDA build of PyTorch installed?)")
    if name == "mps" and not torch.backends.mps.is_available():
        raise SystemExit("--device mps: MPS is not available on this machine")
    return torch.device(name)


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    if device.type == "mps":
        torch.mps.synchronize()


class Eps(nn.Module):
    def __init__(self, ch=64, depth=8):
        super().__init__()
        conv = lambda i, o: nn.Conv2d(i, o, 3, padding=1, padding_mode="circular")
        layers = [conv(2, ch), nn.SiLU()]
        for _ in range(depth - 2):
            layers += [conv(ch, ch), nn.SiLU()]
        self.net = nn.Sequential(*layers, conv(ch, 1))

    def forward(self, x, t):
        tmap = (t.float()/T_STEPS).view(-1, 1, 1, 1).expand_as(x)
        return self.net(torch.cat([x, tmap], dim=1))


def load_data():
    x = np.load("out/train_set.npz")["configs"]
    scale = float(np.sqrt(np.mean(x**2)))
    x = x/scale
    x = np.concatenate([x, -x])
    return torch.tensor(x[:, None], dtype=torch.float32), scale


def loss_step(model, data, abar_d, batch):
    idx = torch.randint(0, len(data), (batch,), device=data.device)
    x0 = data[idx]
    t = torch.randint(0, T_STEPS, (batch,), device=data.device)
    eps = torch.randn_like(x0)
    a = abar_d[t].view(-1, 1, 1, 1)
    return ((eps - model(a.sqrt()*x0 + (1 - a).sqrt()*eps, t))**2).mean()


def train(n_steps=100000, batch=128, lr=2e-4, seed=0, device="auto"):
    torch.manual_seed(seed)
    device = get_device(device)
    print(f"device: {device}" + (f" ({torch.cuda.get_device_name(0)})" if device.type == "cuda" else ""))
    data, scale = load_data()
    data = data.to(device)
    abar_d = abar.to(device)

    model = Eps().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)

    losses = []
    sync(device)
    t0 = time.time()
    for step in range(n_steps):
        loss = loss_step(model, data, abar_d, batch)

        opt.zero_grad()
        loss.backward()
        opt.step()

        losses.append(loss.detach())
        if step % 1000 == 0:
            print(f"step {step:6d}  loss {torch.stack(losses[-1000:]).mean().item():.4f}  {time.time() - t0:.0f} s")
    sync(device)
    t_train = time.time() - t0
    losses = torch.stack(losses).cpu().numpy()

    torch.save(model.state_dict(), "out/ddpm.pt")
    np.savez("out/ddpm_train.npz", losses=losses, t_train=t_train, scale=scale,
             n_steps=n_steps, batch=batch, lr=lr, seed=seed, device=str(device))
    print(f"training took {t_train:.0f} s on {device}")


def load_model(device="auto"):
    device = get_device(device)
    model = Eps()
    model.load_state_dict(torch.load("out/ddpm.pt", map_location="cpu"))
    return model.to(device).eval(), device


def generate(model, device, n, batch=5000):
    beta_d, alpha_d, abar_d = beta.to(device), alpha.to(device), abar.to(device)
    out = []
    with torch.no_grad():
        for start in range(0, n, batch):
            b = min(batch, n - start)
            x = torch.randn(b, 1, L, L, device=device)
            for t in reversed(range(T_STEPS)):
                e = model(x, torch.full((b,), t, device=device))
                x = (x - beta_d[t]/(1 - abar_d[t]).sqrt()*e)/alpha_d[t].sqrt()
                if t > 0:
                    x = x + beta_d[t].sqrt()*torch.randn_like(x)
            out.append(x[:, 0].cpu().numpy())
    return np.concatenate(out)


def make_samples(n=10000, seed=1, device="auto"):
    torch.manual_seed(seed)
    model, device = load_model(device)
    scale = float(np.load("out/ddpm_train.npz")["scale"])
    sync(device)
    t0 = time.time()
    samples = generate(model, device, n)*scale
    sync(device)
    t_gen = (time.time() - t0)/n
    np.savez("out/ddpm_samples.npz", configs=samples.astype(np.float32), t_gen=t_gen, seed=seed, device=str(device))
    print(f"generated {n} configs, {t_gen*1e3:.2f} ms per config on {device}")


def time_cpu(n_gen=10, n_steps=20, batch=128, threads=1, seed=0):
    torch.manual_seed(seed)
    old_threads = torch.get_num_threads()
    torch.set_num_threads(threads)
    device = torch.device("cpu")

    model, _ = load_model("cpu")
    t0 = time.time()
    generate(model, device, n_gen)
    t_gen = (time.time() - t0)/n_gen

    data, _ = load_data()
    model.train()
    opt = torch.optim.Adam(model.parameters(), lr=2e-4)
    t0 = time.time()
    for _ in range(n_steps):
        loss = loss_step(model, data, abar, batch)
        opt.zero_grad()
        loss.backward()
        opt.step()
    t_step = (time.time() - t0)/n_steps

    torch.set_num_threads(old_threads)
    np.savez("out/ddpm_cpu.npz", t_gen=t_gen, t_step=t_step, threads=threads, n_gen=n_gen, n_steps=n_steps, batch=batch)
    print(f"CPU, {threads} thread: {t_gen:.2f} s per config, {t_step:.2f} s per training step")


def plot_all(n_show=6):
    losses = np.load("out/ddpm_train.npz")["losses"]
    ref = np.load("out/reference.npz")["configs"]
    gen = np.load("out/ddpm_samples.npz")["configs"]

    fig, ax = plt.subplots(figsize=(6, 4))
    w = 200
    ax.plot(losses, lw=0.3, alpha=0.4, label="per step")
    ax.plot(np.arange(w - 1, len(losses)), np.convolve(losses, np.ones(w)/w, mode="valid"), label=f"mean over {w} steps")
    ax.set_yscale("log")
    ax.set_xlabel("training step"); ax.set_ylabel("loss"); ax.legend()
    fig.tight_layout(); fig.savefig("out/fig_loss.png", dpi=120)

    vmax = np.percentile(np.abs(ref), 99)
    rng = np.random.default_rng(0)
    pick = rng.choice(len(ref), n_show, replace=False)
    fig, axes = plt.subplots(2, n_show, figsize=(2*n_show, 4.4))
    for k in range(n_show):
        axes[0, k].imshow(gen[k], cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        axes[1, k].imshow(ref[pick[k]], cmap="RdBu_r", vmin=-vmax, vmax=vmax)
        axes[0, k].set_title(f"m = {gen[k].mean():.2f}", fontsize=9)
        axes[1, k].set_title(f"m = {ref[pick[k]].mean():.2f}", fontsize=9)
        axes[0, k].axis("off"); axes[1, k].axis("off")
    axes[0, 0].text(-3, 8, "DDPM", rotation=90, va="center", ha="right")
    axes[1, 0].text(-3, 8, "Metropolis", rotation=90, va="center", ha="right")
    fig.tight_layout(); fig.savefig("out/fig_configs.png", dpi=120)

    bins = np.linspace(-vmax*1.5, vmax*1.5, 101)
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for ax in axes:
        ax.hist(ref.ravel(), bins=bins, density=True, histtype="step", lw=1.5, label="reference (Metropolis)")
        ax.hist(gen.ravel(), bins=bins, density=True, histtype="step", lw=1.5, label="DDPM")
        ax.set_xlabel(r"$\varphi_x$"); ax.set_ylabel("density"); ax.legend()
    axes[1].set_yscale("log")
    fig.tight_layout(); fig.savefig("out/fig_site_hist.png", dpi=120)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--device", default="auto", choices=["auto", "cpu", "cuda", "mps"])
    args = parser.parse_args()

    train(device=args.device)
    make_samples(device=args.device)
    plot_all()