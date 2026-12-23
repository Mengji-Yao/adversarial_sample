import copy
import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.func import functional_call, jvp
from torchvision import datasets, transforms
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

CLASS_0 = 0
CLASS_1 = 1
MAX_SAMPLES_PER_CLASS = None

WIDTH = 2000
LR = 1.0
MAX_EPOCHS = 2000
CONVERGENCE_LOSS = 1e-3

# MSE modes: "post_sigmoid" (MSE on sigmoid(h)) or "pre_sigmoid" (MSE on h vs {-1, +1})
MSE_MODE = "post_sigmoid"

# PGD attack settings on converged model M1
PGD_EPS = 0.3
PGD_ALPHA = 0.02
PGD_STEPS = 40

torch.manual_seed(SEED)
np.random.seed(SEED)


class NTKLinear(nn.Module):
    def __init__(self, in_features, out_features, sigma_w=1.0, sigma_b=0.0):
        super().__init__()
        self.in_features = in_features
        self.sigma_w = sigma_w
        self.sigma_b = sigma_b
        self.weight = nn.Parameter(torch.randn(out_features, in_features))
        if sigma_b > 0:
            self.bias = nn.Parameter(torch.randn(out_features))
        else:
            self.register_parameter("bias", None)

    def forward(self, x):
        # Explicit NTK scaling by 1/sqrt(in_features)
        out = F.linear(x, self.weight) * (self.sigma_w / math.sqrt(self.in_features))
        if self.bias is not None:
            out = out + self.sigma_b * self.bias
        return out


class NTK_MLP(nn.Module):
    def __init__(self, input_dim=784, width=2000):
        super().__init__()
        self.fc1 = NTKLinear(input_dim, width, sigma_w=math.sqrt(2.0), sigma_b=0.0)
        self.fc2 = NTKLinear(width, width, sigma_w=math.sqrt(2.0), sigma_b=0.0)
        self.fc3 = NTKLinear(width, 1, sigma_w=1.0, sigma_b=0.0)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x))
        x = F.relu(self.fc2(x))
        return self.fc3(x).squeeze(-1)  # Pre-sigmoid logits h(w, x), shape: (N,)


def load_binary_mnist(class_0=0, class_1=1, max_per_class=None):
    dataset = datasets.MNIST(
        root="./data", train=True, download=True, transform=transforms.ToTensor()
    )
    idx_0 = (dataset.targets == class_0).nonzero(as_tuple=True)[0]
    idx_1 = (dataset.targets == class_1).nonzero(as_tuple=True)[0]

    if max_per_class is not None:
        idx_0 = idx_0[:max_per_class]
        idx_1 = idx_1[:max_per_class]

    indices = torch.cat([idx_0, idx_1])
    perm = torch.randperm(len(indices))
    indices = indices[perm]

    X = dataset.data[indices].float() / 255.0
    y_raw = dataset.targets[indices]
    y = (y_raw == class_1).float()
    return X.to(DEVICE), y.to(DEVICE)


def train_gd(model, X, y, lr=1.0, max_epochs=2000, tol=1e-3, mse_mode="post_sigmoid"):
    criterion = nn.MSELoss()
    y_pm1 = 2.0 * y - 1.0
    model.train()

    for epoch in range(1, max_epochs + 1):
        model.zero_grad()
        h = model(X)

        if mse_mode == "post_sigmoid":
            loss = criterion(torch.sigmoid(h), y)
        elif mse_mode == "pre_sigmoid":
            loss = criterion(h, y_pm1)
        else:
            raise ValueError(f"Unknown mse_mode: {mse_mode}")

        loss.backward()

        # Plain full-batch GD without momentum or weight decay
        with torch.no_grad():
            for p in model.parameters():
                p -= lr * p.grad

        if epoch == 1 or epoch % 50 == 0 or loss.item() < tol:
            with torch.no_grad():
                preds = (torch.sigmoid(h) >= 0.5).float()
                acc = (preds == y).float().mean().item()
            print(f"Epoch {epoch:4d} | MSE Loss: {loss.item():.6f} | Train Acc: {acc*100:.2f}%")

        if loss.item() < tol:
            print(f"Converged at epoch {epoch} (loss < {tol}).")
            break

    return model


def generate_pgd_adversarial(
    model, X, y, eps=0.3, alpha=0.02, steps=40, batch_size=256, mse_mode="post_sigmoid"
):
    model.eval()
    criterion = nn.MSELoss(reduction="sum")
    X_adv_list = []

    for i in range(0, len(X), batch_size):
        x_batch = X[i : i + batch_size].detach().clone()
        y_batch = y[i : i + batch_size]
        y_pm1_batch = 2.0 * y_batch - 1.0

        x_adv = x_batch.clone()
        for _ in range(steps):
            x_adv.requires_grad_(True)
            h = model(x_adv)

            if mse_mode == "post_sigmoid":
                # Float64 avoids sigmoid derivative underflow at extreme logits
                loss = criterion(torch.sigmoid(h.double()), y_batch.double())
            elif mse_mode == "pre_sigmoid":
                # Push across h=0 boundary rather than maximizing quadratic MSE for |h|>1
                loss = -(y_pm1_batch * h).sum()
            else:
                raise ValueError(f"Unknown mse_mode: {mse_mode}")

            grad = torch.autograd.grad(loss, x_adv)[0]

            with torch.no_grad():
                x_adv = x_adv + alpha * grad.sign()
                x_adv = torch.max(torch.min(x_adv, x_batch + eps), x_batch - eps)
                x_adv = torch.clamp(x_adv, 0.0, 1.0)

        X_adv_list.append(x_adv.detach())

    return torch.cat(X_adv_list, dim=0)


@torch.no_grad()
def compute_outputs_and_linear_terms(M0, M1, X, X_adv, batch_size=256):
    M0.eval()
    M1.eval()

    params_0 = dict(M0.named_parameters())
    params_1 = dict(M1.named_parameters())
    delta_params = {k: params_1[k] - params_0[k] for k in params_0}

    def forward_h(params, x_in):
        return functional_call(M0, params, (x_in,))

    def forward_f(params, x_in):
        return torch.sigmoid(functional_call(M0, params, (x_in,)))

    results = {
        "h0": [], "h0_adv": [], "h1": [], "h1_adv": [],
        "f0": [], "f0_adv": [], "f1": [], "f1_adv": [],
        "lin_h": [], "lin_h_adv": [], "lin_f": [], "lin_f_adv": [],
    }

    for i in range(0, len(X), batch_size):
        xb = X[i : i + batch_size]
        xb_adv = X_adv[i : i + batch_size]

        h1 = M1(xb)
        h1_adv = M1(xb_adv)
        f1 = torch.sigmoid(h1)
        f1_adv = torch.sigmoid(h1_adv)

        # First-order Taylor term: grad_w h(w0; x)^T (w1 - w0)
        h0, lin_h = jvp(lambda p: forward_h(p, xb), (params_0,), (delta_params,))
        h0_adv, lin_h_adv = jvp(lambda p: forward_h(p, xb_adv), (params_0,), (delta_params,))

        f0, lin_f = jvp(lambda p: forward_f(p, xb), (params_0,), (delta_params,))
        f0_adv, lin_f_adv = jvp(lambda p: forward_f(p, xb_adv), (params_0,), (delta_params,))

        results["h0"].append(h0.cpu().numpy())
        results["h0_adv"].append(h0_adv.cpu().numpy())
        results["h1"].append(h1.cpu().numpy())
        results["h1_adv"].append(h1_adv.cpu().numpy())

        results["f0"].append(f0.cpu().numpy())
        results["f0_adv"].append(f0_adv.cpu().numpy())
        results["f1"].append(f1.cpu().numpy())
        results["f1_adv"].append(f1_adv.cpu().numpy())

        results["lin_h"].append(lin_h.cpu().numpy())
        results["lin_h_adv"].append(lin_h_adv.cpu().numpy())
        results["lin_f"].append(lin_f.cpu().numpy())
        results["lin_f_adv"].append(lin_f_adv.cpu().numpy())

    return {k: np.concatenate(v) for k, v in results.items()}


def analyze_and_plot(res, y_np, mse_mode="post_sigmoid"):
    metrics = {}
    for name in ["f", "h"]:
        total = res[f"{name}1_adv"] - res[f"{name}1"]
        init = res[f"{name}0_adv"] - res[f"{name}0"]
        linear = res[f"lin_{name}_adv"] - res[f"lin_{name}"]
        nonlin = total - init - linear  # Residual higher-order term
        metrics[name] = {
            "total": total,
            "init": init,
            "linear": linear,
            "nonlin": nonlin,
        }

    print(f"\n================ Summary Statistics (MSE: {mse_mode}) ================")
    for name, label in [("f", "Post-sigmoid f"), ("h", "Pre-sigmoid h")]:
        print(f"\n--- {label} ---")
        for cls in [0, 1]:
            mask = (y_np == cls)
            m = metrics[name]
            print(
                f"Class {cls} (n={mask.sum()}): "
                f"Total={m['total'][mask].mean():+.4f} (±{m['total'][mask].std():.4f}) | "
                f"Init={m['init'][mask].mean():+.4f} (±{m['init'][mask].std():.4f}) | "
                f"Linear={m['linear'][mask].mean():+.4f} (±{m['linear'][mask].std():.4f}) | "
                f"Nonlin={m['nonlin'][mask].mean():+.4f} (±{m['nonlin'][mask].std():.4f})"
            )

    fig1, axes1 = plt.subplots(2, 2, figsize=(12, 8))
    for row, (name, title_prefix) in enumerate([("f", "Post-sigmoid f"), ("h", "Pre-sigmoid h")]):
        for col, cls in enumerate([0, 1]):
            ax = axes1[row, col]
            mask = (y_np == cls)
            ax.hist(metrics[name]["total"][mask], bins=50, alpha=0.6, label=f"t=conv: $\\tilde{{{name}}}-{{{name}}}$")
            ax.hist(metrics[name]["init"][mask], bins=50, alpha=0.6, label=f"t=0: $\\tilde{{{name}}}-{{{name}}}$")
            ax.set_title(f"{title_prefix} | Class {cls} (MSE-{mse_mode}: t=conv vs t=0)")
            ax.set_xlabel("Output Difference")
            ax.set_ylabel("Count")
            ax.legend()
            ax.grid(alpha=0.3)
    plt.tight_layout()
    f1_name = f"part1_mse_{mse_mode}_bullet1_conv_vs_init.png"
    plt.savefig(f1_name, dpi=150)
    plt.close(fig1)

    fig2, axes2 = plt.subplots(2, 2, figsize=(13, 8))
    for row, (name, title_prefix) in enumerate([("f", "Post-sigmoid f"), ("h", "Pre-sigmoid h")]):
        for col, cls in enumerate([0, 1]):
            ax = axes2[row, col]
            mask = (y_np == cls)
            ax.hist(metrics[name]["total"][mask], bins=50, alpha=0.45, label="Total (t=conv)")
            ax.hist(metrics[name]["init"][mask], bins=50, alpha=0.55, label="Init (t=0)")
            ax.hist(metrics[name]["linear"][mask], bins=50, alpha=0.55, label="Linear term")
            ax.hist(metrics[name]["nonlin"][mask], bins=50, alpha=0.65, label="Non-linear term")
            ax.set_title(f"{title_prefix} Partition | Class {cls} (MSE-{mse_mode})")
            ax.set_xlabel("Contribution to Adversarial Shift")
            ax.set_ylabel("Count")
            ax.legend()
            ax.grid(alpha=0.3)
    plt.tight_layout()
    f2_name = f"part1_mse_{mse_mode}_bullet2_partition.png"
    plt.savefig(f2_name, dpi=150)
    plt.close(fig2)
    print(f"\nPlots saved to '{f1_name}' and '{f2_name}'.")


def main():
    print(f"Running on device: {DEVICE} | MSE_MODE: {MSE_MODE}")
    X, y = load_binary_mnist(CLASS_0, CLASS_1, MAX_SAMPLES_PER_CLASS)
    print(f"Loaded binary MNIST ({CLASS_0} vs {CLASS_1}): {len(X)} samples.")

    M0 = NTK_MLP(input_dim=784, width=WIDTH).to(DEVICE)
    M1 = copy.deepcopy(M0)

    print("\nStarting Plain Full-batch GD training with MSE loss...")
    M1 = train_gd(
        M1, X, y, lr=LR, max_epochs=MAX_EPOCHS, tol=CONVERGENCE_LOSS, mse_mode=MSE_MODE
    )

    print("\nGenerating PGD adversarial examples on M1...")
    X_adv = generate_pgd_adversarial(
        M1, X, y, eps=PGD_EPS, alpha=PGD_ALPHA, steps=PGD_STEPS, mse_mode=MSE_MODE
    )

    with torch.no_grad():
        adv_preds = (torch.sigmoid(M1(X_adv)) >= 0.5).float()
        adv_acc = (adv_preds == y).float().mean().item()
        print(f"M1 Accuracy on Adversarial Examples: {adv_acc*100:.2f}%")

    print("\nComputing outputs and exact linear terms via JVP...")
    res = compute_outputs_and_linear_terms(M0, M1, X, X_adv)

    analyze_and_plot(res, y.cpu().numpy(), mse_mode=MSE_MODE)


if __name__ == "__main__":
    main()