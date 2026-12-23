import os
import copy
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
import numpy as np
from tqdm import tqdm
from scipy.sparse.linalg import svds
from torchvision import datasets, transforms
import matplotlib
matplotlib.use("Agg")  # 适配远程无图形界面服务器
import matplotlib.pyplot as plt

# ==========================================
# 1. 全局实验超参数 (严格沿用 Han et al. 2022 设置)
# ==========================================
SEED = 42
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

debug = False          # 【关键】必须设为 False 才能完整训练至 "perfect" convergence！
SAVE_DIR = "./part2_checkpoints"
os.makedirs(SAVE_DIR, exist_ok=True)

# 数据集参数 (MNIST 10分类，沿用原代码 Pad 到 32x32 及标准化)
im_size = 28
padded_im_size = 32
C = 10
input_ch = 1
MNIST_MEAN = 0.1307
MNIST_STD = 0.3081

# MLP 网络结构参数 (Step 1: simpler MLP, 标准参数化, 无需太宽)
MLP_HIDDEN_DIM = 512   # 3-layer MLP: 1024 -> 512 -> 512 -> 10

# 优化器与训练周期参数 (确保充分收敛进入 Neural Collapse 阶段)
epochs = 350
lr_decay = 0.1
epochs_lr_decay = [epochs // 3, epochs * 2 // 3]
batch_size = 128
momentum = 0.9
weight_decay = 5e-4

# Han et al. 2022 原代码针对两种损失调优的最佳学习率
LR_CONFIG = {
    "MSELoss": 0.0184,
    "CrossEntropyLoss": 0.0679,
}

# Neural Collapse 追踪的 epoch 节点 (沿用原代码，可按需精简以加速)
epoch_list = [
    1, 5, 10, 20, 35, 50, 77, 101, 121, 158, 188, 225, 268, 300, 350
]

# Figure 11 对抗鲁棒性评测参数 (在标准化前的原始像素空间 [0, 1] 定义扰动预算 eps)
PGD_STEPS = 20
LINF_EPS_LIST = [0.0, 0.02, 0.05, 0.08, 0.10, 0.15, 0.20, 0.25, 0.30]
L2_EPS_LIST = [0.0, 0.25, 0.50, 0.75, 1.00, 1.25, 1.50, 2.00]

torch.manual_seed(SEED)
np.random.seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)


# ==========================================
# 2. Simpler MLP 模型定义 (标准参数化 + 暴露 .fc 供 Hook 挂载)
# ==========================================
class SimpleMLP(nn.Module):
    def __init__(self, input_dim=32 * 32, hidden_dim=512, num_classes=10):
        super().__init__()
        self.feature_extractor = nn.Sequential(
            nn.Flatten(),
            nn.Linear(input_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )
        # 命名为 self.fc，与原版代码的 classifier = model.fc 无缝兼容
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        h = self.feature_extractor(x)
        out = self.fc(h)
        return out


# ==========================================
# 3. 图表指标记录容器 (沿用原代码)
# ==========================================
class Graphs:
    def __init__(self):
        self.epochs = []
        self.accuracy = []
        self.loss = []
        self.reg_loss = []
        self.Sw_invSb = []       # NC1
        self.norm_M_CoV = []     # NC2
        self.norm_W_CoV = []     # NC2
        self.cos_M = []          # NC2
        self.cos_W = []          # NC2
        self.W_M_dist = []       # NC3
        self.NCC_mismatch = []   # NC4
        self.MSE_wd_features = []
        self.LNC1 = []
        self.LNC23 = []
        self.Lperp = []


# ==========================================
# 4. 单 Epoch 训练函数 (沿用原代码逻辑)
# ==========================================
def train_one_epoch(model, loss_name, criterion, num_classes, train_loader, optimizer, epoch):
    model.train()
    total_loss = 0.0
    total_acc = 0.0
    n_batches = 0

    for batch_idx, (data, target) in enumerate(train_loader, start=1):
        if data.shape[0] != batch_size:
            continue

        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        out = model(data)

        if loss_name == "CrossEntropyLoss":
            loss = criterion(out, target)
        elif loss_name == "MSELoss":
            loss = criterion(out, F.one_hot(target, num_classes=num_classes).float())

        loss.backward()
        optimizer.step()

        acc = torch.mean((torch.argmax(out, dim=1) == target).float()).item()
        total_loss += loss.item()
        total_acc += acc
        n_batches += 1

        if debug and batch_idx > 20:
            break

    if epoch == 1 or epoch % 25 == 0 or epoch == epochs:
        print(
            f"[{loss_name}] Epoch {epoch:3d}/{epochs} | "
            f"Avg Batch Loss: {total_loss/n_batches:.6f} | "
            f"Avg Batch Acc: {total_acc/n_batches*100:.2f}%"
        )


# ==========================================
# 5. Neural Collapse 收敛质量分析函数 (沿用原代码并加固数值稳定性)
# ==========================================
@torch.no_grad()
def analysis(graphs, model, loss_name, criterion_summed, num_classes, loader, epoch):
    model.eval()

    # 挂载临时 forward hook 提取倒数第二层特征 h
    feat_holder = {}
    def hook_fn(module, inp, out):
        feat_holder["value"] = inp[0].detach()

    handle = model.fc.register_forward_hook(hook_fn)

    N = [0 for _ in range(C)]
    mean = [0 for _ in range(C)]
    Sw = 0
    loss = 0.0
    net_correct = 0
    NCC_match_net = 0

    for computation in ["Mean", "Cov"]:
        for batch_idx, (data, target) in enumerate(loader, start=1):
            data, target = data.to(device), target.to(device)
            output = model(data)
            h = feat_holder["value"].view(data.shape[0], -1)

            if computation == "Mean":
                if loss_name == "CrossEntropyLoss":
                    loss += criterion_summed(output, target).item()
                elif loss_name == "MSELoss":
                    loss += criterion_summed(
                        output, F.one_hot(target, num_classes=num_classes).float()
                    ).item()

            for c in range(C):
                idxs = (target == c).nonzero(as_tuple=True)[0]
                if len(idxs) == 0:
                    continue
                h_c = h[idxs, :]

                if computation == "Mean":
                    mean[c] += torch.sum(h_c, dim=0)
                    N[c] += h_c.shape[0]
                elif computation == "Cov":
                    z = h_c - mean[c].unsqueeze(0)
                    cov = torch.matmul(z.unsqueeze(-1), z.unsqueeze(1))
                    Sw += torch.sum(cov, dim=0)

                    net_pred = torch.argmax(output[idxs, :], dim=1)
                    net_correct += (net_pred == target[idxs]).sum().item()

                    # 向量化计算到各类别中心的距离
                    NCC_scores = torch.cdist(h_c, M.T, p=2.0)
                    NCC_pred = torch.argmin(NCC_scores, dim=1)
                    NCC_match_net += (NCC_pred == net_pred).sum().item()

            if debug and batch_idx > 20:
                break

        if computation == "Mean":
            for c in range(C):
                mean[c] /= N[c]
            M = torch.stack(mean).T  # shape: (hidden_dim, C)
            loss /= sum(N)
        elif computation == "Cov":
            Sw /= sum(N)

    handle.remove()  # 及时移除 hook，保持模型干净以便后续保存和攻击

    graphs.epochs.append(epoch)
    graphs.loss.append(loss)
    graphs.accuracy.append(net_correct / sum(N))
    graphs.NCC_mismatch.append(1.0 - NCC_match_net / sum(N))

    reg_loss = loss
    for param in model.parameters():
        reg_loss += 0.5 * weight_decay * torch.sum(param ** 2).item()
    graphs.reg_loss.append(reg_loss)

    muG = torch.mean(M, dim=1, keepdim=True)
    M_ = M - muG
    Sb = torch.matmul(M_, M_.T) / C

    classifier = model.fc
    W = classifier.weight
    M_norms = torch.norm(M_, dim=0)
    W_norms = torch.norm(W.T, dim=0)

    graphs.norm_M_CoV.append((torch.std(M_norms) / torch.mean(M_norms)).item())
    graphs.norm_W_CoV.append((torch.std(W_norms) / torch.mean(W_norms)).item())

    if loss_name == "MSELoss":
        wd = 0.5 * weight_decay
        St = Sw + Sb
        size_last_layer = Sb.shape[0]
        eye_P = torch.eye(size_last_layer, device=device)
        eye_C = torch.eye(C, device=device)

        St_inv = torch.linalg.inv(St + (wd / (wd + 1)) * (muG @ muG.T) + wd * eye_P)
        w_LS = 1.0 / C * (M.T - 1.0 / (1.0 + wd) * muG.T) @ St_inv
        b_LS = (1.0 / C * torch.ones(C, device=device) - w_LS @ muG.T.squeeze(0)) / (1.0 + wd)
        w_LS_ = torch.cat([w_LS, b_LS.unsqueeze(-1)], dim=1)
        b = classifier.bias
        w_ = torch.cat([W, b.unsqueeze(-1)], dim=1)

        LNC1 = 0.5 * (torch.trace(w_LS @ (Sw + wd * eye_P) @ w_LS.T) + wd * torch.norm(b_LS) ** 2)
        LNC23 = 0.5 / C * torch.norm(w_LS @ M + b_LS.unsqueeze(1) - eye_C) ** 2

        A1 = torch.cat([St + muG @ muG.T + wd * eye_P, muG], dim=1)
        A2 = torch.cat([muG.T, torch.ones([1, 1], device=device) + wd], dim=1)
        A = torch.cat([A1, A2], dim=0)
        Lperp = 0.5 * torch.trace((w_ - w_LS_) @ A @ (w_ - w_LS_).T)

        MSE_wd_features = 0.5 * (
            loss + 0.5 * weight_decay * (torch.norm(W) ** 2 + torch.norm(b) ** 2).item()
        )
        graphs.MSE_wd_features.append(MSE_wd_features)
        graphs.LNC1.append(LNC1.item())
        graphs.LNC23.append(LNC23.item())
        graphs.Lperp.append(Lperp.item())

    Sw_np = Sw.cpu().numpy()
    Sb_np = Sb.cpu().numpy()
    eigvec, eigval, _ = svds(Sb_np, k=C - 1)
    inv_Sb = eigvec @ np.diag(eigval ** (-1)) @ eigvec.T
    graphs.Sw_invSb.append(float(np.trace(Sw_np @ inv_Sb)))

    normalized_M = M_ / torch.norm(M_, "fro")
    normalized_W = W.T / torch.norm(W.T, "fro")
    graphs.W_M_dist.append((torch.norm(normalized_W - normalized_M) ** 2).item())

    def coherence(V):
        G = V.T @ V
        G += torch.ones((C, C), device=device) / (C - 1)
        G -= torch.diag(torch.diag(G))
        return torch.norm(G, 1).item() / (C * (C - 1))

    graphs.cos_M.append(coherence(M_ / M_norms))
    graphs.cos_W.append(coherence(W.T / W_norms))


# ==========================================
# 6. 复现 Han et al. 2022 Figure 11: 对抗鲁棒性评估 (PGD L_inf & L_2)
# ==========================================
def evaluate_pgd_robustness(model, test_loader, eps, norm="linf", steps=20, max_batches=None):
    """
    在测试集上评估标准 PGD 对抗准确率。
    注意：test_loader 输出的是经过 Pad 但未 Normalize 的 [0, 1] 图像，
    我们在 [0, 1] 空间施加扰动并裁剪，前向送入模型时再做 Normalize(0.1307, 0.3081)，
    保证物理像素扰动幅度严格准确！
    """
    model.eval()
    if eps == 0.0:
        correct, total = 0, 0
        with torch.no_grad():
            for b_idx, (x_raw, y) in enumerate(test_loader):
                x_raw, y = x_raw.to(device), y.to(device)
                x_norm = (x_raw - MNIST_MEAN) / MNIST_STD
                preds = model(x_norm).argmax(dim=1)
                correct += (preds == y).sum().item()
                total += y.size(0)
                if max_batches and b_idx + 1 >= max_batches:
                    break
        return correct / total

    alpha = 2.5 * eps / steps
    correct, total = 0, 0

    for b_idx, (x_raw, y) in enumerate(test_loader):
        x_raw, y = x_raw.to(device), y.to(device)
        x_adv = x_raw.clone()

        # 随机起点初始化 (Standard PGD)
        if norm == "linf":
            x_adv = x_adv + torch.empty_like(x_adv).uniform_(-eps, eps)
            x_adv = torch.clamp(x_adv, 0.0, 1.0)

        for _ in range(steps):
            x_adv.requires_grad_(True)
            x_norm = (x_adv - MNIST_MEAN) / MNIST_STD
            logits = model(x_norm)

            # 使用 Margin Loss (CW-style: z_true - max_{c != y} z_c) 评估真实决策边界鲁棒性，
            # 彻底避免 CE 模型因 Logits 过大导致 Softmax 梯度消失 (Gradient Masking) 的假象！
            one_hot = F.one_hot(y, num_classes=C).bool()
            real_logit = logits[one_hot]
            other_logit = logits.masked_fill(one_hot, -1e9).max(dim=1)[0]
            # 最小化 (real - other) 等价于最大化 (other - real)
            adv_obj = (other_logit - real_logit).sum()

            grad = torch.autograd.grad(adv_obj, x_adv)[0]

            with torch.no_grad():
                if norm == "linf":
                    x_adv = x_adv + alpha * grad.sign()
                    x_adv = torch.max(torch.min(x_adv, x_raw + eps), x_raw - eps)
                elif norm == "l2":
                    g_norm = torch.norm(grad.view(grad.size(0), -1), p=2, dim=1).view(-1, 1, 1, 1) + 1e-12
                    x_adv = x_adv + alpha * (grad / g_norm)
                    delta = x_adv - x_raw
                    d_norm = torch.norm(delta.view(delta.size(0), -1), p=2, dim=1).view(-1, 1, 1, 1)
                    factor = torch.min(torch.ones_like(d_norm), eps / (d_norm + 1e-12))
                    x_adv = x_raw + delta * factor

                x_adv = torch.clamp(x_adv, 0.0, 1.0)

        with torch.no_grad():
            preds = model((x_adv - MNIST_MEAN) / MNIST_STD).argmax(dim=1)
            correct += (preds == y).sum().item()
            total += y.size(0)

        if max_batches and b_idx + 1 >= max_batches:
            break

    return correct / total


# ==========================================
# 7. 绘图汇总函数 (NC 收敛曲线对比 + Figure 11 鲁棒性对比)
# ==========================================
def plot_nc_and_robustness(graphs_mse, graphs_ce, rob_results):
    # 图 1: Neural Collapse 收敛曲线对比 (验证 "perfect" convergence)
    fig, axes = plt.subplots(2, 3, figsize=(16, 9))

    axes[0, 0].semilogy(graphs_mse.epochs, graphs_mse.reg_loss, "o-", label="MSE")
    axes[0, 0].semilogy(graphs_ce.epochs, graphs_ce.reg_loss, "s-", label="CE")
    axes[0, 0].set_title("Regularized Training Loss")
    axes[0, 0].set_xlabel("Epoch")
    axes[0, 0].legend()
    axes[0, 0].grid(alpha=0.3)

    axes[0, 1].plot(graphs_mse.epochs, 100 * (1 - np.array(graphs_mse.accuracy)), "o-", label="MSE")
    axes[0, 1].plot(graphs_ce.epochs, 100 * (1 - np.array(graphs_ce.accuracy)), "s-", label="CE")
    axes[0, 1].set_title("Training Error (%)")
    axes[0, 1].set_xlabel("Epoch")
    axes[0, 1].legend()
    axes[0, 1].grid(alpha=0.3)

    axes[0, 2].semilogy(graphs_mse.epochs, graphs_mse.Sw_invSb, "o-", label="MSE")
    axes[0, 2].semilogy(graphs_ce.epochs, graphs_ce.Sw_invSb, "s-", label="CE")
    axes[0, 2].set_title("NC1: Within-Class Variation Tr(Sw Sb^-1)")
    axes[0, 2].set_xlabel("Epoch")
    axes[0, 2].legend()
    axes[0, 2].grid(alpha=0.3)

    axes[1, 0].plot(graphs_mse.epochs, graphs_mse.cos_M, "o-", label="MSE (Means)")
    axes[1, 0].plot(graphs_ce.epochs, graphs_ce.cos_M, "s-", label="CE (Means)")
    axes[1, 0].set_title("NC2: Simplex ETF Equiangularity")
    axes[1, 0].set_xlabel("Epoch")
    axes[1, 0].legend()
    axes[1, 0].grid(alpha=0.3)

    axes[1, 1].plot(graphs_mse.epochs, graphs_mse.W_M_dist, "o-", label="MSE")
    axes[1, 1].plot(graphs_ce.epochs, graphs_ce.W_M_dist, "s-", label="CE")
    axes[1, 1].set_title("NC3: Self-Duality ||W^T - M||^2")
    axes[1, 1].set_xlabel("Epoch")
    axes[1, 1].legend()
    axes[1, 1].grid(alpha=0.3)

    axes[1, 2].plot(graphs_mse.epochs, graphs_mse.NCC_mismatch, "o-", label="MSE")
    axes[1, 2].plot(graphs_ce.epochs, graphs_ce.NCC_mismatch, "s-", label="CE")
    axes[1, 2].set_title("NC4: Mismatch from Nearest Class Center")
    axes[1, 2].set_xlabel("Epoch")
    axes[1, 2].legend()
    axes[1, 2].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("part2_nc_convergence_mse_vs_ce.png", dpi=150)
    plt.close(fig)

    # 图 2: 复现 Han et al. 2022 Figure 11 (MSE vs CE 对抗鲁棒性曲线)
    fig_rob, axes_rob = plt.subplots(1, 2, figsize=(12, 5))

    axes_rob[0].plot(LINF_EPS_LIST, np.array(rob_results["mse_linf"]) * 100, "o-", linewidth=2, label="Mt-MSE")
    axes_rob[0].plot(LINF_EPS_LIST, np.array(rob_results["ce_linf"]) * 100, "s--", linewidth=2, label="Mt-CE")
    axes_rob[0].set_title("Adversarial Robustness (PGD-$L_\\infty$)")
    axes_rob[0].set_xlabel("Perturbation Radius $\\epsilon$ ($L_\\infty$)")
    axes_rob[0].set_ylabel("Test Adversarial Accuracy (%)")
    axes_rob[0].legend()
    axes_rob[0].grid(alpha=0.3)

    axes_rob[1].plot(L2_EPS_LIST, np.array(rob_results["mse_l2"]) * 100, "o-", linewidth=2, label="Mt-MSE")
    axes_rob[1].plot(L2_EPS_LIST, np.array(rob_results["ce_l2"]) * 100, "s--", linewidth=2, label="Mt-CE")
    axes_rob[1].set_title("Adversarial Robustness (PGD-$L_2$)")
    axes_rob[1].set_xlabel("Perturbation Radius $\\epsilon$ ($L_2$)")
    axes_rob[1].set_ylabel("Test Adversarial Accuracy (%)")
    axes_rob[1].legend()
    axes_rob[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig("part2_fig11_robustness_mse_vs_ce.png", dpi=150)
    plt.close(fig_rob)
    print("\nSaved plots:")
    print("  - 'part2_nc_convergence_mse_vs_ce.png'")
    print("  - 'part2_fig11_robustness_mse_vs_ce.png'")


# ==========================================
# 8. 完整训练单种损失的封装流程
# ==========================================
def run_training_pipeline(M0, loss_name, train_loader, analysis_loader):
    print(f"\n==========================================")
    print(f"Starting Training under {loss_name} (from shared M0)")
    print(f"==========================================")

    # 【严格要求】从同一个初始化模型 M0 深拷贝起步！
    model = copy.deepcopy(M0).to(device)
    lr = LR_CONFIG[loss_name]

    if loss_name == "CrossEntropyLoss":
        criterion = nn.CrossEntropyLoss()
        criterion_summed = nn.CrossEntropyLoss(reduction="sum")
    elif loss_name == "MSELoss":
        criterion = nn.MSELoss()
        criterion_summed = nn.MSELoss(reduction="sum")

    optimizer = optim.SGD(
        model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay
    )
    lr_scheduler = optim.lr_scheduler.MultiStepLR(
        optimizer, milestones=epochs_lr_decay, gamma=lr_decay
    )

    graphs = Graphs()
    for epoch in range(1, epochs + 1):
        train_one_epoch(model, loss_name, criterion, C, train_loader, optimizer, epoch)
        lr_scheduler.step()

        if epoch in epoch_list or (debug and epoch == 1):
            analysis(graphs, model, loss_name, criterion_summed, C, analysis_loader, epoch)
            print(
                f"  -> [NC Check @ Epoch {epoch:3d}] Train Acc: {graphs.accuracy[-1]*100:.2f}% | "
                f"NC1 Tr(SwSb^-1): {graphs.Sw_invSb[-1]:.4e} | NC3 ||W-M||^2: {graphs.W_M_dist[-1]:.4f}"
            )

        if debug and epoch >= 2:
            break

    return model, graphs


# ==========================================
# 9. 主程序: Step 1 & Step 2 完整执行
# ==========================================
def main():
    print(f"Running Part 2 on device: {device} | debug={debug}")

    # 训练与 NC 分析用数据加载器 (含 Pad 与 Normalize，与 Han et al. 2022 一致)
    transform_train = transforms.Compose([
        transforms.Pad((padded_im_size - im_size) // 2),
        transforms.ToTensor(),
        transforms.Normalize(MNIST_MEAN, MNIST_STD),
    ])
    # 对抗评测用加载器 (仅 Pad 与 ToTensor 保持在 [0, 1]，前向时在函数内做 Normalize)
    transform_raw_padded = transforms.Compose([
        transforms.Pad((padded_im_size - im_size) // 2),
        transforms.ToTensor(),
    ])

    train_loader = torch.utils.data.DataLoader(
        datasets.MNIST("./data", train=True, download=True, transform=transform_train),
        batch_size=batch_size, shuffle=True,
    )
    analysis_loader = torch.utils.data.DataLoader(
        datasets.MNIST("./data", train=True, download=True, transform=transform_train),
        batch_size=256, shuffle=False,
    )
    test_raw_loader = torch.utils.data.DataLoader(
        datasets.MNIST("./data", train=False, download=True, transform=transform_raw_padded),
        batch_size=256, shuffle=False,
    )

    # ------------------------------------------
    # Step 2 (Part A): 创建并保存共享的初始化模型 M0
    # ------------------------------------------
    M0 = SimpleMLP(
        input_dim=padded_im_size * padded_im_size,
        hidden_dim=MLP_HIDDEN_DIM,
        num_classes=C,
    ).to(device)

    m0_path = os.path.join(SAVE_DIR, "M0.pt")
    torch.save(M0.state_dict(), m0_path)
    print(f"\n[Step 2] Saved shared initialization model M0 to '{m0_path}'.")

    # ------------------------------------------
    # Step 1 & Step 2 (Part B): 用同一个 M0 分别跑满 MSE 与 CE 训练并保存
    # ------------------------------------------
    Mt_MSE, graphs_mse = run_training_pipeline(M0, "MSELoss", train_loader, analysis_loader)
    mt_mse_path = os.path.join(SAVE_DIR, "Mt-MSE.pt")
    torch.save(Mt_MSE.state_dict(), mt_mse_path)
    print(f"[Step 2] Saved converged MSE model Mt-MSE to '{mt_mse_path}'.")

    Mt_CE, graphs_ce = run_training_pipeline(M0, "CrossEntropyLoss", train_loader, analysis_loader)
    mt_ce_path = os.path.join(SAVE_DIR, "Mt-CE.pt")
    torch.save(Mt_CE.state_dict(), mt_ce_path)
    print(f"[Step 2] Saved converged CE model Mt-CE to '{mt_ce_path}'.")

    # ------------------------------------------
    # Step 1 (Figure 11 复现): 对比 Mt-MSE 与 Mt-CE 的对抗鲁棒性
    # ------------------------------------------
    print("\n==========================================")
    print("Evaluating Adversarial Robustness (Reproducing Figure 11)...")
    print("==========================================")
    max_eval_batches = 5 if debug else None

    rob_results = {"mse_linf": [], "ce_linf": [], "mse_l2": [], "ce_l2": []}

    print("\n--- PGD L_inf Attack ---")
    for eps in LINF_EPS_LIST:
        acc_mse = evaluate_pgd_robustness(Mt_MSE, test_raw_loader, eps, norm="linf", steps=PGD_STEPS, max_batches=max_eval_batches)
        acc_ce = evaluate_pgd_robustness(Mt_CE, test_raw_loader, eps, norm="linf", steps=PGD_STEPS, max_batches=max_eval_batches)
        rob_results["mse_linf"].append(acc_mse)
        rob_results["ce_linf"].append(acc_ce)
        print(f"L_inf eps={eps:.3f} | Mt-MSE Acc: {acc_mse*100:6.2f}% | Mt-CE Acc: {acc_ce*100:6.2f}%")

    print("\n--- PGD L_2 Attack ---")
    for eps in L2_EPS_LIST:
        acc_mse = evaluate_pgd_robustness(Mt_MSE, test_raw_loader, eps, norm="l2", steps=PGD_STEPS, max_batches=max_eval_batches)
        acc_ce = evaluate_pgd_robustness(Mt_CE, test_raw_loader, eps, norm="l2", steps=PGD_STEPS, max_batches=max_eval_batches)
        rob_results["mse_l2"].append(acc_mse)
        rob_results["ce_l2"].append(acc_ce)
        print(f"L_2   eps={eps:.3f} | Mt-MSE Acc: {acc_mse*100:6.2f}% | Mt-CE Acc: {acc_ce*100:6.2f}%")

    # 保存所有统计数据供后续 Step 3 分析使用
    torch.save(
        {"graphs_mse": graphs_mse.__dict__, "graphs_ce": graphs_ce.__dict__, "rob_results": rob_results},
        os.path.join(SAVE_DIR, "part2_metrics.pt"),
    )

    plot_nc_and_robustness(graphs_mse, graphs_ce, rob_results)


if __name__ == "__main__":
    main()
