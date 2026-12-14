from __future__ import annotations

import argparse
import json
import math
import time

import numpy as np
import pandas as pd
import torch

from . import config as C
from .model import LSTMBaseline, SceneSocialTransformer, constant_velocity

def pick_device():
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


OBS = torch.arange(-C.OBS_LEN + 1, 1)
FUT = torch.arange(1, C.PRED_LEN + 1)


class Windows:
    def __init__(self, path, device):
        z = np.load(path)
        self.device = device
        self.POS = torch.from_numpy(z["POS"]).to(device)
        self.split = {}
        for s in ("train", "val", "test"):
            self.split[s] = {k: torch.from_numpy(z[f"{s}_{k}"].astype(np.int64)).to(device)
                             for k in ("rid", "agent", "t", "nbr", "cond", "run")}

    def n(self, s):
        return len(self.split[s]["rid"])

    def batch(self, s, idx, flip=None):
        d = {k: v[idx] for k, v in self.split[s].items()}
        rid, a, t, nbr = d["rid"], d["agent"], d["t"], d["nbr"]
        to = t[:, None] + OBS.to(t.device)
        tf = t[:, None] + FUT.to(t.device)
        hist = self.POS[rid[:, None], to, a[:, None]]
        fut = self.POS[rid[:, None], tf, a[:, None]]
        mask = nbr >= 0
        nb = nbr.clamp(min=0)
        nbr_hist = self.POS[rid[:, None, None], to[:, None, :], nb[:, :, None]]
        if flip is not None:  # every layout is mirror-symmetric about y = EXIT_Y
            f = flip[:, None, None]
            hist = torch.where(f, hist * torch.tensor([1, -1.0], device=hist.device) + torch.tensor([0, 2 * C.EXIT_Y], device=hist.device), hist)
            fut = torch.where(f, fut * torch.tensor([1, -1.0], device=hist.device) + torch.tensor([0, 2 * C.EXIT_Y], device=hist.device), fut)
            fn = flip[:, None, None, None]
            nbr_hist = torch.where(fn, nbr_hist * torch.tensor([1, -1.0], device=hist.device) + torch.tensor([0, 2 * C.EXIT_Y], device=hist.device), nbr_hist)
        return hist, nbr_hist, mask, d["cond"], fut, d


def errors(pred, fut):
    return torch.linalg.norm(pred - fut, dim=-1)


@torch.no_grad()
def evaluate(model, data, split, bs=4096, max_n=None):
    model_eval = model is not None
    if model_eval:
        model.eval()
    n = data.n(split)
    idx_all = torch.arange(n, device=data.device)
    if max_n and n > max_n:
        g = torch.Generator().manual_seed(0)
        idx_all = idx_all[torch.randperm(n, generator=g)[:max_n].to(data.device)]
    out = []
    for i in range(0, len(idx_all), bs):
        hist, nh, m, cond, fut, _ = data.batch(split, idx_all[i:i + bs])
        pred = model(hist, nh, m, cond) if model_eval else constant_velocity(hist)
        out.append(errors(pred, fut).float().cpu())
    e = torch.cat(out)
    return e, idx_all.cpu()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["sst", "lstm", "cv"], default="sst")
    ap.add_argument("--geometry", choices=["aware", "blind"], default="aware")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--samples_per_epoch", type=int, default=300_000)
    ap.add_argument("--bs", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--layers", type=int, default=4)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--no_test", action="store_true")
    a = ap.parse_args()

    tag = a.tag or (f"{a.model}_{a.geometry}_s{a.seed}" if a.model == "sst" else f"{a.model}_s{a.seed}")
    out = C.RUNS_DIR / tag
    out.mkdir(parents=True, exist_ok=True)
    json.dump(vars(a), open(out / "config.json", "w"), indent=2)
    device = pick_device()
    torch.manual_seed(a.seed); np.random.seed(a.seed)
    data = Windows(C.DATA_DIR / "windows.npz", device)

    if a.model == "cv":
        e, idx = evaluate(None, data, "test")
        save_test(out, data, e, idx)
        return

    model = (SceneSocialTransformer(a.geometry == "aware", a.d, a.layers, dropout=a.dropout)
             if a.model == "sst" else LSTMBaseline(a.d)).to(device)
    print(tag, "params", sum(p.numel() for p in model.parameters() if p.requires_grad), flush=True)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.wd)
    steps_per_epoch = a.samples_per_epoch // a.bs
    total = steps_per_epoch * a.epochs
    warm = max(1, int(0.03 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / total))))
    n_train = data.n("train")
    best, hist_rows = float("inf"), []
    g = torch.Generator(device="cpu").manual_seed(a.seed)
    for ep in range(a.epochs):
        model.train()
        t0, run_loss = time.time(), 0.0
        for _ in range(steps_per_epoch):
            idx = torch.randint(0, n_train, (a.bs,), generator=g).to(device)
            flip = (torch.rand(a.bs, generator=g) < 0.5).to(device)
            hist, nh, m, cond, fut, _ = data.batch("train", idx, flip)
            pred = model(hist, nh, m, cond)
            loss = torch.sqrt(((pred - fut) ** 2).sum(-1) + 1e-6).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            run_loss += loss.item()
        e, _ = evaluate(model, data, "val", max_n=100_000)
        row = dict(epoch=ep + 1, train_ade=run_loss / steps_per_epoch, val_ade=e.mean().item(),
                   val_fde=e[:, -1].mean().item(), sec=time.time() - t0)
        hist_rows.append(row)
        print({k: round(v, 4) for k, v in row.items()}, flush=True)
        if row["val_fde"] < best:
            best = row["val_fde"]
            torch.save(model.state_dict(), out / "model.pt")
    pd.DataFrame(hist_rows).to_csv(out / "history.csv", index=False)
    if not a.no_test:
        model.load_state_dict(torch.load(out / "model.pt", map_location=device))
        e, idx = evaluate(model, data, "test")
        save_test(out, data, e, idx)


def save_test(out, data, e, idx):
    s = data.split["test"]
    np.savez_compressed(out / "test_errors.npz", err=e.numpy().astype(np.float16),
                        idx=idx.numpy(), cond=s["cond"].cpu().numpy()[idx.numpy()],
                        run=s["run"].cpu().numpy()[idx.numpy()])
    print("test ADE", e.mean().item(), "FDE@5s", e[:, -1].mean().item(), flush=True)


if __name__ == "__main__":
    main()
