from __future__ import annotations

import glob
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.colors import LinearSegmentedColormap, TwoSlopeNorm
from matplotlib.patches import Polygon as MplPolygon
from scipy import stats

from . import config as C
from . import geometry as G
from .model import SceneSocialTransformer
from .train import Windows, pick_device
from .viz_sim import DIV, INK, INK2, XLIM, YLIM, draw_layout, overlay_walls, save

RES = C.ROOT / "results"
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#8c8c8c"
FAMILIES = {
    "Geometry-aware SST": ("sst_aware_s*", BLUE),
    "Geometry-blind SST": ("sst_blind_s*", ORANGE),
    "LSTM (no map, no neighbours)": ("lstm_s*", AQUA),
    "Constant velocity": ("cv_s*", GRAY),
}
N_BOOT = 10_000
HORIZON = np.arange(1, C.PRED_LEN + 1) * C.SAMPLE_DT
DIFF_CMAP = LinearSegmentedColormap.from_list("div", [ORANGE, "#f2f2f2", BLUE])


def load_family(pattern):
    files = sorted(glob.glob(str(C.RUNS_DIR / pattern / "test_errors.npz")))
    if not files:
        return None, 0
    errs = [np.load(f)["err"].astype(np.float32) for f in files]
    z = np.load(files[0])
    order = np.argsort(z["idx"])
    for f, e in zip(files, errs):
        assert (np.load(f)["idx"] == z["idx"]).all()
    return np.stack([e[order] for e in errs]), len(files)


def test_meta(data: Windows):
    s = {k: v.cpu().numpy() for k, v in data.split["test"].items()}
    POS = data.POS.cpu().numpy()
    cur = POS[s["rid"], s["t"], s["agent"]]
    end = POS[s["rid"], s["t"] + C.PRED_LEN, s["agent"]]
    near = np.zeros(len(cur), bool)
    import shapely
    for ci, cond in enumerate(C.CONDITIONS):
        m = s["cond"] == ci
        ref = G.divider(cond if cond != "none" else "square")  # control: where a divider would be
        near[m] = shapely.distance(ref, shapely.points(cur[m, 0], cur[m, 1])) < C.NEAR_DIVIDER_DIST
    return pd.DataFrame(dict(cond=s["cond"], run=s["run"], x=cur[:, 0], y=cur[:, 1], zone=near,
                             disp5=np.linalg.norm(end - cur, axis=1)))


def run_means(values, meta, mask):
    df = pd.DataFrame(dict(v=values[mask], cond=meta.cond[mask].to_numpy(), run=meta.run[mask].to_numpy()))
    return df.groupby(["cond", "run"]).v.agg(["sum", "count"]).reset_index()


# Resample whole test runs, since windows from the same run are correlated.
def boot_ci(sums, counts, rng):
    n = len(sums)
    idx = rng.integers(0, n, (N_BOOT, n))
    b = sums[idx].sum(1) / counts[idx].sum(1)
    return np.percentile(b, [2.5, 97.5])


def holm(p):
    p = np.asarray(p, float); order = np.argsort(p); m = len(p)
    adj = np.empty(m); running = 0
    for k, i in enumerate(order):
        running = max(running, (m - k) * p[i]); adj[i] = min(1.0, running)
    return adj


def main():
    RES.mkdir(exist_ok=True)
    device = pick_device()
    data = Windows(C.DATA_DIR / "windows.npz", device)
    meta = test_meta(data)
    fam = {}
    for label, (pat, col) in FAMILIES.items():
        e, n = load_family(pat)
        if e is not None:
            fam[label] = dict(err=e, n_seeds=n, color=col)
    print({k: v["n_seeds"] for k, v in fam.items()})
    rng = np.random.default_rng(0)

    rows = []
    for label, f in fam.items():
        e = f["err"].mean(0)
        seed_fde = f["err"][:, :, -1]
        for region, rmask in [("all", np.ones(len(meta), bool)), ("near_divider", meta.zone.to_numpy())]:
            for ci, cond in enumerate(C.CONDITIONS):
                m = rmask & (meta.cond.to_numpy() == ci)
                rm_f = run_means(e[:, -1], meta, m); rm_a = run_means(e.mean(1), meta, m)
                lo, hi = boot_ci(rm_f["sum"].to_numpy(), rm_f["count"].to_numpy(), rng)
                seed_means = [seed_fde[s][m].mean() for s in range(f["n_seeds"])]
                rows.append(dict(model=label, region=region, condition=cond, n_windows=int(m.sum()),
                                 true_disp_5s=meta.disp5.to_numpy()[m].mean(),
                                 ADE=e[m].mean(), FDE=e[m, -1].mean(), FDE_lo=lo, FDE_hi=hi,
                                 FDE_seed_sd=np.std(seed_means, ddof=1) if len(seed_means) > 1 else np.nan,
                                 miss_rate_1m=(e[m, -1] > 1.0).mean()))
    main = pd.DataFrame(rows)
    main["FDE_over_disp"] = main.FDE / main.true_disp_5s
    if "Constant velocity" in fam:
        cv = main[main.model == "Constant velocity"].set_index(["region", "condition"]).FDE
        main["skill_vs_CV"] = 1 - main.FDE / cv.loc[list(zip(main.region, main.condition))].to_numpy()
    main.to_csv(RES / "table_main.csv", index=False)

    A, B = fam["Geometry-aware SST"]["err"].mean(0), fam["Geometry-blind SST"]["err"].mean(0)
    gain_rows = []
    for region, rmask in [("all", np.ones(len(meta), bool)), ("near_divider", meta.zone.to_numpy())]:
        pvals = []
        for ci, cond in enumerate(C.CONDITIONS):
            m = rmask & (meta.cond.to_numpy() == ci)
            ra, rb = run_means(A[:, -1], meta, m), run_means(B[:, -1], meta, m)
            d_sum = (rb["sum"] - ra["sum"]).to_numpy(); cnt = ra["count"].to_numpy()
            lo, hi = boot_ci(d_sum, cnt, rng)
            idx = rng.integers(0, len(cnt), (N_BOOT, len(cnt)))
            rel = 100 * d_sum[idx].sum(1) / rb["sum"].to_numpy()[idx].sum(1)
            per_run_a, per_run_b = ra["sum"] / ra["count"], rb["sum"] / rb["count"]
            p = stats.wilcoxon(per_run_b, per_run_a).pvalue
            pvals.append(p)
            gain_rows.append(dict(region=region, condition=cond, FDE_blind=B[m, -1].mean(), FDE_aware=A[m, -1].mean(),
                                  gain_m=B[m, -1].mean() - A[m, -1].mean(), gain_lo=lo, gain_hi=hi,
                                  gain_pct=100 * (B[m, -1].mean() - A[m, -1].mean()) / B[m, -1].mean(),
                                  gain_pct_lo=np.percentile(rel, 2.5), gain_pct_hi=np.percentile(rel, 97.5),
                                  runs_improved=int((per_run_b > per_run_a).sum()), n_runs=len(cnt),
                                  wilcoxon_p=p))
        for r, padj in zip(gain_rows[-len(C.CONDITIONS):], holm(pvals)):
            r["wilcoxon_p_holm"] = padj
    gain = pd.DataFrame(gain_rows)
    desc = pd.DataFrame([G.descriptors(c) for c in C.CONDITIONS])
    gain = gain.merge(desc, on="condition")
    gain.to_csv(RES / "table_geometry_gain.csv", index=False)

    shape_rows = []
    for label, f in fam.items():
        e = f["err"].mean(0)
        for region, rmask in [("all", np.ones(len(meta), bool)), ("near_divider", meta.zone.to_numpy())]:
            rm = run_means(e[:, -1], meta, rmask)
            rm["v"] = rm["sum"] / rm["count"]
            M = rm.pivot(index="run", columns="cond", values="v").to_numpy()
            fr = stats.friedmanchisquare(*M.T)
            ctrl = M[:, 0]
            ps = [stats.wilcoxon(M[:, k], ctrl).pvalue for k in range(1, M.shape[1])]
            padj = holm(ps)
            kendall_w = fr.statistic / (M.shape[0] * (M.shape[1] - 1))
            for k in range(1, M.shape[1]):
                shape_rows.append(dict(model=label, region=region, condition=C.CONDITIONS[k],
                                       FDE=M[:, k].mean(), FDE_control=ctrl.mean(),
                                       diff_vs_control=M[:, k].mean() - ctrl.mean(),
                                       wilcoxon_p_holm=padj[k - 1], friedman_chi2=fr.statistic,
                                       friedman_p=fr.pvalue, kendall_W=kendall_w))
    shape = pd.DataFrame(shape_rows)
    shape.to_csv(RES / "table_shape_effect.csv", index=False)

    corr = []
    for region in ("all", "near_divider"):
        g = gain[(gain.region == region) & (gain.condition != "none")]
        a_fde = main[(main.model == "Geometry-aware SST") & (main.region == region) & (main.condition != "none")].set_index("condition").FDE
        b_fde = main[(main.model == "Geometry-blind SST") & (main.region == region) & (main.condition != "none")].set_index("condition").FDE
        for d in ["frontal_width", "depth", "perimeter", "compactness", "convexity", "gap_to_exit"]:
            dv = g.set_index("condition")[d]
            for target, y in [("gain_pct", g.set_index("condition").gain_pct), ("FDE_blind", b_fde), ("FDE_aware", a_fde)]:
                r = stats.spearmanr(dv.loc[y.index], y)
                corr.append(dict(region=region, descriptor=d, target=target, spearman_rho=r.statistic, p=r.pvalue))
    pd.DataFrame(corr).to_csv(RES / "table_descriptor_correlation.csv", index=False)

    write_latex(main, gain)
    json.dump({k: v["n_seeds"] for k, v in fam.items()}, open(RES / "seeds.json", "w"))

    fig_fde_by_shape(main)
    fig_normalized(main)
    fig_gain(gain)
    fig_horizon(fam, meta)
    fig_spatial(A, B, meta)
    fig_training_curves()
    fig_descriptors(gain)
    fig_examples(data, meta, A, B, device)
    print(gain[gain.region == "all"][["condition", "FDE_blind", "FDE_aware", "gain_pct", "gain_pct_lo",
                                      "gain_pct_hi", "wilcoxon_p_holm"]].round(4).to_string())
    print(gain[gain.region == "near_divider"][["condition", "FDE_blind", "FDE_aware", "gain_pct", "gain_pct_lo",
                                           "gain_pct_hi", "wilcoxon_p_holm"]].round(4).to_string())
    print(shape.drop_duplicates(["model", "region"])[["model", "region", "friedman_chi2", "friedman_p", "kendall_W"]].to_string())


def write_latex(main, gain):
    lines = [r"\begin{tabular}{lrrrrrr}", r"\toprule",
             r"Divider & CV FDE & LSTM FDE & Blind FDE & Aware FDE & Gain (\%) & $p_\mathrm{Holm}$ \\", r"\midrule"]
    for region in ("all", "near_divider"):
        label = "All test windows" if region == "all" else r"Within 1.5 m of the divider"
        lines.append(r"\multicolumn{7}{l}{\emph{" + label + r"}} \\")
        for cond in C.CONDITIONS:
            def f(mname):
                r = main[(main.model == mname) & (main.region == region) & (main.condition == cond)]
                return f"{r.FDE.iloc[0]:.3f}" if len(r) else "--"
            g = gain[(gain.region == region) & (gain.condition == cond)].iloc[0]
            lines.append(f"{C.PRETTY[cond]} & {f('Constant velocity')} & {f('LSTM (no map, no neighbours)')} & "
                         f"{f('Geometry-blind SST')} & {f('Geometry-aware SST')} & "
                         f"{g.gain_pct:.1f} [{g.gain_pct_lo:.1f}, {g.gain_pct_hi:.1f}] & {g.wilcoxon_p_holm:.3g} \\\\")
        lines.append(r"\midrule")
    lines[-1] = r"\bottomrule"; lines.append(r"\end{tabular}")
    (RES / "table_main.tex").write_text("\n".join(lines))


def _ylabels(ax):
    ax.set_yticks(range(len(C.CONDITIONS)), [C.PRETTY[c] for c in C.CONDITIONS]); ax.invert_yaxis()


def fig_fde_by_shape(main):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), sharey=True)
    for ax, region, title in [(axes[0], "all", "All test windows"), (axes[1], "near_divider", f"Within {C.NEAR_DIVIDER_DIST} m of the divider")]:
        offs = {"Geometry-aware SST": -0.2, "Geometry-blind SST": 0.0, "LSTM (no map, no neighbours)": 0.2}
        for label, off in offs.items():
            d = main[(main.model == label) & (main.region == region)].set_index("condition").loc[C.CONDITIONS]
            y = np.arange(len(C.CONDITIONS)) + off
            ax.errorbar(d.FDE, y, xerr=[d.FDE - d.FDE_lo, d.FDE_hi - d.FDE], fmt="o", ms=5, color=FAMILIES[label][1],
                        ecolor=FAMILIES[label][1], elinewidth=1.2, capsize=0, label=label, mec="white", mew=0.8)
        cv = main[(main.model == "Constant velocity") & (main.region == region)].set_index("condition").loc[C.CONDITIONS]
        ax.scatter(cv.FDE, np.arange(len(C.CONDITIONS)), marker="|", s=90, color=GRAY, label="Constant velocity", zorder=3)
        ax.set_title(title, color=INK); ax.set_xlabel("final displacement error at 5 s (m), 95% CI")
        ax.grid(axis="x", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
        for k in range(len(C.CONDITIONS)):
            ax.axhline(k + 0.5, color="#f0f0f0", lw=0.6, zorder=0)
    _ylabels(axes[0])
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=4, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("5-second forecast error by divider shape (same 3.5 s observation window)", color=INK)
    fig.tight_layout(rect=(0, 0.05, 1, 1)); save(fig, "res_fde_by_shape")


def fig_normalized(main):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, region, title in [(axes[0], "all", "All test windows"), (axes[1], "near_divider", f"Within {C.NEAR_DIVIDER_DIST} m of the divider")]:
        for label, off in [("Geometry-aware SST", -0.12), ("Geometry-blind SST", 0.12)]:
            d = main[(main.model == label) & (main.region == region)].set_index("condition").loc[C.CONDITIONS]
            ax.scatter(d.FDE_over_disp, np.arange(len(C.CONDITIONS)) + off, s=36, color=FAMILIES[label][1],
                       edgecolor="white", lw=0.8, label=label, zorder=3)
        ax.set_title(title, color=INK); ax.set_xlabel("FDE@5 s ÷ true 5 s displacement")
        ax.grid(axis="x", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
    _ylabels(axes[0])
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.04))
    fig.suptitle("Forecast error relative to how far people actually walked in the 5 s", color=INK)
    fig.tight_layout(rect=(0, 0.05, 1, 1)); save(fig, "res_fde_normalized")


def fig_gain(gain):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6), sharey=True)
    for ax, region, title in [(axes[0], "all", "All test windows"), (axes[1], "near_divider", f"Within {C.NEAR_DIVIDER_DIST} m of the divider")]:
        g = gain[gain.region == region].set_index("condition").loc[C.CONDITIONS]
        y = np.arange(len(C.CONDITIONS))
        cols = [GRAY if c == "none" else BLUE for c in C.CONDITIONS]
        ax.barh(y, g.gain_pct, height=0.6, color=cols, edgecolor="white", lw=2)
        ax.errorbar(g.gain_pct, y, xerr=[g.gain_pct - g.gain_pct_lo, g.gain_pct_hi - g.gain_pct], fmt="none",
                    ecolor=INK, elinewidth=1)
        for k, (v, p, hi) in enumerate(zip(g.gain_pct, g.wilcoxon_p_holm, g.gain_pct_hi)):
            star = "***" if p < 0.001 else "**" if p < 0.01 else "*" if p < 0.05 else "n.s."
            ax.text(max(hi, 0) + 0.3, k, f"{v:.1f}%  {star}", va="center", fontsize=7.5, color=INK)
        ax.axvline(0, color=INK, lw=0.8)
        ax.set_title(title, color=INK); ax.set_xlabel("FDE reduction from seeing the divider (%), 95% CI")
        ax.grid(axis="x", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
        ax.set_xlim(min(-2, g.gain_pct_lo.min() - 1), g.gain_pct_hi.max() * 1.35 + 2)
    _ylabels(axes[0])
    fig.suptitle("RQ2: improvement of the 5 s forecast when the model sees the divider geometry\n"
                 "(paired Wilcoxon over test runs, Holm-corrected: * p<.05, ** p<.01, *** p<.001)", color=INK, fontsize=9.5)
    fig.tight_layout(); save(fig, "res_geometry_gain")


def fig_horizon(fam, meta):
    fig, ax = plt.subplots(figsize=(5, 3.4))
    for label, f in fam.items():
        e = f["err"].mean(0)
        ax.plot(HORIZON, e.mean(0), color=f["color"], lw=2, marker="o", ms=4, label=label, mec="white")
    ax.set_xlabel("prediction horizon (s)"); ax.set_ylabel("mean displacement error (m)")
    ax.grid(color="#e6e6e6", lw=0.6); ax.legend(frameon=False, fontsize=7.5); ax.set_xticks(HORIZON[1::2])
    ax.set_title("Error growth with horizon, all layouts pooled", color=INK)
    fig.tight_layout(); save(fig, "res_error_vs_horizon")

    fig, axes = plt.subplots(3, 3, figsize=(9, 7), sharex=True, sharey=True)
    for ax, (ci, cond) in zip(axes.flat, enumerate(C.CONDITIONS)):
        m = (meta.cond.to_numpy() == ci) & meta.zone.to_numpy()
        for label in ["Geometry-blind SST", "Geometry-aware SST"]:
            e = fam[label]["err"].mean(0)[m]
            ax.plot(HORIZON, e.mean(0), color=fam[label]["color"], lw=2, label=label)
        ax.set_title(C.PRETTY[cond], color=INK); ax.grid(color="#e6e6e6", lw=0.6)
    for ax in axes[-1]: ax.set_xlabel("horizon (s)")
    for ax in axes[:, 0]: ax.set_ylabel("error (m)")
    axes[0, 0].legend(frameon=False, fontsize=7)
    fig.suptitle(f"Error vs horizon within {C.NEAR_DIVIDER_DIST} m of the divider, per layout", color=INK)
    fig.tight_layout(); save(fig, "res_error_vs_horizon_per_shape")


def fig_spatial(A, B, meta):
    res = 0.5
    xb = np.arange(4.0, 12.0 + res, res); yb = np.arange(1.0, 9.0 + res, res)
    for name, vals, cmap, norm, lab in [
            ("res_spatial_gain", B[:, -1] - A[:, -1], DIFF_CMAP, None, "FDE blind − aware (m); blue = geometry helps"),
            ("res_spatial_fde_aware", A[:, -1], LinearSegmentedColormap.from_list("e", ["#ffffff", BLUE, "#0b2e59"]), None,
             "FDE of geometry-aware model (m)")]:
        fig, axes = plt.subplots(3, 3, figsize=(8.5, 7.6))
        maps = []
        for ci, cond in enumerate(C.CONDITIONS):
            m = meta.cond.to_numpy() == ci
            S, _, _ = np.histogram2d(meta.x[m], meta.y[m], [xb, yb], weights=vals[m])
            N, _, _ = np.histogram2d(meta.x[m], meta.y[m], [xb, yb])
            with np.errstate(invalid="ignore", divide="ignore"):
                maps.append(np.where(N >= 30, S / N, np.nan).T)
        if name == "res_spatial_gain":
            v = np.nanpercentile(np.abs(np.concatenate([x.ravel() for x in maps])), 98)
            norm = TwoSlopeNorm(0, -v, v)
        else:
            norm = plt.Normalize(0, np.nanpercentile(np.concatenate([x.ravel() for x in maps]), 98))
        for ax, cond, M in zip(axes.flat, C.CONDITIONS, maps):
            draw_layout(ax, cond, sink=False)
            im = ax.pcolormesh(xb, yb, np.ma.masked_invalid(M), cmap=cmap, norm=norm, zorder=2)
            overlay_walls(ax, cond)
            ax.set_xlim(4, 12); ax.set_ylim(1, 9); ax.set_title(C.PRETTY[cond], color=INK)
        cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.01); cb.set_label(lab)
        fig.suptitle("Binned by the person's position at forecast time (0.5 m cells, ≥30 windows)", color=INK)
        save(fig, name)


def fig_training_curves():
    fig, ax = plt.subplots(figsize=(5, 3.2))
    for label, (pat, col) in FAMILIES.items():
        for k, f in enumerate(sorted(glob.glob(str(C.RUNS_DIR / pat / "history.csv")))):
            h = pd.read_csv(f)
            ax.plot(h.epoch, h.val_fde, color=col, lw=1.4, alpha=0.85, label=label if k == 0 else None)
    ax.set_xlabel("epoch"); ax.set_ylabel("validation FDE at 5 s (m)"); ax.grid(color="#e6e6e6", lw=0.6)
    ax.legend(frameon=False, fontsize=7.5); ax.set_title("Training curves (each line = one training seed)", color=INK)
    fig.tight_layout(); save(fig, "res_training_curves")


def fig_descriptors(gain):
    g = gain[(gain.condition != "none")]
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.2), sharey=True)
    for ax, d, lab in zip(axes, ["frontal_width", "depth", "compactness"],
                          ["frontal width across flow (m)", "depth along flow (m)", "compactness 4πA/P² (1 = circle)"]):
        for region, col in [("all", GRAY), ("near_divider", BLUE)]:
            gg = g[g.region == region]
            ax.scatter(gg[d], gg.gain_pct, s=36, color=col, edgecolor="white", lw=0.8,
                       label="all windows" if region == "all" else "near divider", zorder=3)
            if region == "near_divider":
                for _, r in gg.iterrows():
                    ax.annotate(C.PRETTY[r.condition].replace(" rectangle", " rect."), (r[d], r.gain_pct),
                                xytext=(4, 3), textcoords="offset points", fontsize=6.5, color=INK2)
            rho = stats.spearmanr(gg[d], gg.gain_pct).statistic
            ax.text(0.02, 0.97 if region == "near_divider" else 0.88, f"ρ = {rho:+.2f} ({'near divider' if region == 'near_divider' else 'all'})",
                    transform=ax.transAxes, fontsize=7, color=col, va="top")
        ax.set_xlabel(lab); ax.grid(color="#e6e6e6", lw=0.6)
    axes[0].set_ylabel("geometry gain (% FDE reduction)"); axes[-1].legend(frameon=False, fontsize=7, loc="lower right")
    fig.suptitle("Which shape properties make geometry information valuable? (8 shapes, exploratory Spearman ρ)", color=INK)
    fig.tight_layout(); save(fig, "res_descriptor_gain")


@torch.no_grad()
def fig_examples(data, meta, A, B, device):
    models = {}
    for g in ("aware", "blind"):
        m = SceneSocialTransformer(g == "aware").to(device)
        m.load_state_dict(torch.load(C.RUNS_DIR / f"sst_{g}_s0" / "model.pt", map_location=device)); m.eval()
        models[g] = m
    fig, axes = plt.subplots(3, 3, figsize=(9, 8.4))
    for ax, (ci, cond) in zip(axes.flat, enumerate(C.CONDITIONS)):
        cx, cy = C.DIVIDER_CENTER
        near = ((meta.cond.to_numpy() == ci) & (np.abs(meta.x - (cx - 2.0)) < 1.2) & (np.abs(meta.y - cy) < 1.5)).to_numpy()
        idx = np.nonzero(near)[0]
        diff = (B[idx, -1] - A[idx, -1])
        # median of the top decile rather than the single best case
        top = idx[np.argsort(diff)[::-1][:max(1, len(idx) // 10)]]
        pick = int(top[len(top) // 2])
        hist, nh, mk, cond_t, fut, _ = data.batch("test", torch.tensor([pick], device=device))
        pa = models["aware"](hist, nh, mk, cond_t)[0].cpu().numpy()
        pb = models["blind"](hist, nh, mk, cond_t)[0].cpu().numpy()
        h, f, n = hist[0].cpu().numpy(), fut[0].cpu().numpy(), nh[0].cpu().numpy()
        draw_layout(ax, cond, sink=False)
        for k in range(n.shape[0]):
            if mk[0, k]:
                ax.plot(n[k, :, 0], n[k, :, 1], color="#c8c8c8", lw=0.8, zorder=3)
                ax.add_patch(plt.Circle(n[k, -1], C.AGENT_RADIUS, fc="#dcdcdc", ec="white", lw=0.4, zorder=3))
        ax.plot(h[:, 0], h[:, 1], color=INK, lw=2, zorder=6, label="observed 3.5 s")
        ax.plot(*np.r_[h[-1:], f].T, color=INK, lw=1.4, ls="--", marker="o", ms=2.5, zorder=6, label="ground truth 5 s")
        ax.plot(*np.r_[h[-1:], pb].T, color=ORANGE, lw=1.8, marker="o", ms=2.5, zorder=7, label="geometry-blind")
        ax.plot(*np.r_[h[-1:], pa].T, color=BLUE, lw=1.8, marker="o", ms=2.5, zorder=8, label="geometry-aware")
        ax.set_xlim(4.0, 11.5); ax.set_ylim(1.5, 8.5)
        ax.set_title(f"{C.PRETTY[cond]}\nFDE blind {np.linalg.norm(pb[-1]-f[-1]):.2f} m, aware {np.linalg.norm(pa[-1]-f[-1]):.2f} m",
                     fontsize=8, color=INK)
    axes[0, 0].legend(fontsize=6.5, frameon=True, loc="lower left")
    fig.suptitle("Example forecasts near the divider (window chosen at the median of the top decile of geometry gain)",
                 color=INK, fontsize=9)
    fig.tight_layout(); save(fig, "res_examples")


if __name__ == "__main__":
    main()
