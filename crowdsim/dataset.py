from __future__ import annotations

import numpy as np
import pandas as pd

from . import config as C

STEP = int(round(C.SAMPLE_DT / (C.SIM_DT * C.RECORD_EVERY)))
WIN = C.OBS_LEN + C.PRED_LEN


def run_split(run: int) -> str:
    if run < C.SPLIT["train"]:
        return "train"
    if run < C.SPLIT["train"] + C.SPLIT["val"]:
        return "val"
    return "test"


def dense_positions(df: pd.DataFrame) -> np.ndarray:
    df = df[df.frame % STEP == 0]
    t = (df.frame // STEP).to_numpy()
    ids = df.id.to_numpy()
    ids = ids - ids.min()
    out = np.full((t.max() + 1, C.N_AGENTS, 2), np.nan, np.float32)
    out[t, ids, 0] = df.x.to_numpy()
    out[t, ids, 1] = df.y.to_numpy()
    return out


def windows_for_run(P: np.ndarray, stride_steps: int):
    T, A, _ = P.shape
    present = ~np.isnan(P[..., 0])
    cs = np.concatenate([np.zeros((1, A), int), np.cumsum(present, 0)], 0)
    ts = np.arange(C.OBS_LEN - 1, T - C.PRED_LEN, stride_steps)
    full = (cs[ts + C.PRED_LEN + 1] - cs[ts - C.OBS_LEN + 1]) == WIN
    agents, times, nbrs = [], [], []
    for k, t in enumerate(ts):
        a_idx = np.nonzero(full[k])[0]
        if len(a_idx) == 0:
            continue
        cur = P[t]
        d = np.linalg.norm(cur[a_idx, None, :] - cur[None, :, :], axis=-1)
        d[np.isnan(d)] = np.inf
        d[np.arange(len(a_idx)), a_idx] = np.inf
        order = np.argsort(d, 1)[:, :C.MAX_NEIGHBORS]
        dsel = np.take_along_axis(d, order, 1)
        order[dsel > C.NEIGHBOR_RADIUS] = -1
        agents.append(a_idx)
        times.append(np.full(len(a_idx), t))
        nbrs.append(order)
    return np.concatenate(agents), np.concatenate(times), np.concatenate(nbrs).astype(np.int16)


def build():
    rng = np.random.default_rng(C.BASE_SEED)
    tmax = 0
    per_run = []
    for ci, cond in enumerate(C.CONDITIONS):
        df = pd.read_parquet(C.DATA_DIR / "sim" / f"{cond}.parquet")
        for run, g in df.groupby("run"):
            P = dense_positions(g)
            tmax = max(tmax, P.shape[0])
            split = run_split(int(run))
            stride = int(round((C.TRAIN_STRIDE if split == "train" else C.EVAL_STRIDE) / C.SAMPLE_DT))
            a, t, nb = windows_for_run(P, stride)
            per_run.append((ci, int(run), split, P, a, t, nb))
        print(cond, "loaded", flush=True)

    R = len(per_run)
    POS = np.full((R, tmax, C.N_AGENTS, 2), np.nan, np.float32)
    out = {s: dict(rid=[], agent=[], t=[], nbr=[], cond=[], run=[]) for s in ("train", "val", "test")}
    run_cond, run_idx = np.zeros(R, np.int16), np.zeros(R, np.int16)
    for rid, (ci, run, split, P, a, t, nb) in enumerate(per_run):
        POS[rid, :P.shape[0]] = P
        run_cond[rid], run_idx[rid] = ci, run
        o = out[split]
        o["rid"].append(np.full(len(a), rid)); o["agent"].append(a); o["t"].append(t)
        o["nbr"].append(nb); o["cond"].append(np.full(len(a), ci)); o["run"].append(np.full(len(a), run))

    arrays = dict(POS=POS, run_cond=run_cond, run_idx=run_idx)
    for split, o in out.items():
        cat = {k: np.concatenate(v) for k, v in o.items()}
        if split == "train":  # same number of training windows for every layout
            n_min = np.bincount(cat["cond"]).min()
            keep = np.concatenate([rng.choice(np.nonzero(cat["cond"] == c)[0], n_min, replace=False)
                                   for c in range(len(C.CONDITIONS))])
            keep.sort()
            cat = {k: v[keep] for k, v in cat.items()}
        for k, v in cat.items():
            arrays[f"{split}_{k}"] = v
        print(split, "windows per condition:", np.bincount(cat["cond"]).tolist(), flush=True)
    np.savez_compressed(C.DATA_DIR / "windows.npz", **arrays)


if __name__ == "__main__":
    build()
