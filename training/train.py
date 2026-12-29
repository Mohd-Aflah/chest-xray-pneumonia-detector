"""Train the chest X-ray classifier. Copyright (c) 2026 Mohammed Aflah. MIT Licence.

python training/train.py pneumoniamnist_64.npz
Writes model/weights.bin, model/model.json (with test results) and samples/.
The best epoch and the decision threshold are chosen on the validation set only.
"""

import json, sys, time
from pathlib import Path
import numpy as np, torch
from torch import nn
import torch.nn.functional as F

ROOT, SEED, EPOCHS = Path(__file__).resolve().parents[1], 7, 14
torch.manual_seed(SEED)
np.random.seed(SEED)
torch.set_num_threads(4)


class Net(nn.Module):
    """Four convolution blocks, then an average over the picture. The average makes exact heatmaps possible."""

    def __init__(self, widths=(16, 32, 64, 96)):
        super().__init__()
        w = (1, *widths)
        self.convs = nn.ModuleList(nn.Conv2d(a, b, 3, padding=1, bias=False) for a, b in zip(w, w[1:]))
        self.norms = nn.ModuleList(nn.BatchNorm2d(b) for b in widths)
        self.head = nn.Linear(widths[-1], 1)

    def features(self, x):
        for i, (c, n) in enumerate(zip(self.convs, self.norms)):
            x = F.relu(n(c(x)))
            if i < 3:
                x = F.max_pool2d(x, 2)
        return x

    def forward(self, x):
        return self.head(F.dropout(self.features(x).mean((2, 3)), 0.3, self.training)).squeeze(1)


def auc(y, s):
    order = np.argsort(s, kind="mergesort")
    r = np.empty(len(s))
    sv = s[order]
    i = 0
    while i < len(sv):
        j = i
        while j + 1 < len(sv) and sv[j + 1] == sv[i]:
            j += 1
        r[order[i : j + 1]] = (i + j) / 2 + 1
        i = j + 1
    p = y.sum()
    return float((r[y == 1].sum() - p * (p + 1) / 2) / (p * (len(y) - p)))


def rates(y, s, t):
    h = s >= t
    tp, tn = int((h & (y == 1)).sum()), int((~h & (y == 0)).sum())
    fp, fn = int((h & (y == 0)).sum()), int((~h & (y == 1)).sum())
    return dict(
        accuracy=(tp + tn) / len(y),
        sensitivity=tp / (tp + fn),
        specificity=tn / (tn + fp),
        true_positive=tp,
        true_negative=tn,
        false_positive=fp,
        false_negative=fn,
    )


def main(path):
    d = np.load(path)
    get = lambda s: (
        torch.tensor(d[f"{s}_images"]).float().div(255).unsqueeze(1),
        d[f"{s}_labels"].ravel().astype(int),
    )
    (xt, yt), (xv, yv), (xs, ys) = map(get, ("train", "val", "test"))
    mean, std = xt.mean().item(), xt.std().item()
    norm = lambda x: (x - mean) / std
    net = Net()
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=1e-3)
    weight = torch.tensor((yt == 0).sum() / (yt == 1).sum()).float()
    T = torch.tensor(yt).float()
    steps = EPOCHS * (len(xt) // 64)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 4e-3, total_steps=steps)

    @torch.no_grad()
    def score(x):
        net.eval()
        return torch.cat([torch.sigmoid(net(norm(b))) for b in x.split(256)]).numpy()

    best = (-1, None)
    for e in range(EPOCHS):
        net.train()
        t0 = time.time()
        for idx in torch.randperm(len(xt))[: len(xt) // 64 * 64].split(64):
            x, n = xt[idx], len(idx)
            a, s = (torch.rand(n) - 0.5) * 0.35, 1 + (
                torch.rand(n) - 0.5
            ) * 0.25  # small turns, zooms, shifts, exposure changes
            th = torch.stack(
                [
                    torch.stack([s * a.cos(), -s * a.sin(), (torch.rand(n) - 0.5) * 0.2], 1),
                    torch.stack([s * a.sin(), s * a.cos(), (torch.rand(n) - 0.5) * 0.2], 1),
                ],
                1,
            )
            x = F.grid_sample(
                x, F.affine_grid(th, x.shape, align_corners=False), padding_mode="border", align_corners=False
            )
            x = (
                x * (1 + (torch.rand(n, 1, 1, 1) - 0.5) * 0.5) + (torch.rand(n, 1, 1, 1) - 0.5) * 0.25
            ).clamp(0, 1)
            loss = F.binary_cross_entropy_with_logits(net(norm(x)), T[idx], pos_weight=weight)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        v = auc(yv, score(xv))
        print(f"epoch {e + 1:2d}  validation AUC {v:.4f}  {time.time() - t0:.1f}s", flush=True)
        if v > best[0]:
            best = (v, {k: t.clone() for k, t in net.state_dict().items()})
    net.load_state_dict(best[1])
    sv = score(xv)
    ts = np.linspace(0.02, 0.98, 193)
    thr = float(
        ts[np.argmax([rates(yv, sv, t)["sensitivity"] + rates(yv, sv, t)["specificity"] for t in ts])]
    )
    ss = score(xs)
    # Fold each batch norm into its convolution so the browser only needs convolutions.
    blob, layers = [], []
    for c, n in zip(net.convs, net.norms):
        g = n.weight / torch.sqrt(n.running_var + n.eps)
        w = c.weight * g[:, None, None, None]
        b = n.bias - n.running_mean * g
        blob += [w, b]
        layers.append([c.in_channels, c.out_channels])
    blob += [net.head.weight, net.head.bias]
    raw = torch.cat([t.detach().reshape(-1) for t in blob]).numpy().astype("<f4")
    (ROOT / "model").mkdir(exist_ok=True)
    raw.tofile(ROOT / "model/weights.bin")
    pick = [i for c in (0, 1) for i in np.where(ys == c)[0][[3, 40, 90]]]
    (ROOT / "samples").mkdir(exist_ok=True)
    d["test_images"][pick].tofile(ROOT / "samples/xrays.bin")
    info = dict(
        size=64,
        layers=layers,
        mean=mean,
        std=std,
        threshold=thr,
        parameters=int(raw.size),
        test_images=len(ys),
        test=dict(auc=auc(ys, ss), **rates(ys, ss, thr)),
        validation_auc=best[0],
        samples=[dict(label=int(ys[i]), probability=float(ss[i])) for i in pick],
    )
    (ROOT / "model/model.json").write_text(json.dumps(info, indent=1))
    print(json.dumps(info["test"], indent=1), "threshold", thr)


if __name__ == "__main__":
    main(sys.argv[1])
