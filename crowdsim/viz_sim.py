from __future__ import annotations

import sys
from multiprocessing import Pool

import imageio_ffmpeg
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import animation
from matplotlib.collections import PatchCollection
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.patches import Circle
from matplotlib.patches import Polygon as MplPolygon

from . import config as C
from . import geometry as G

plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "savefig.dpi": 300, "figure.dpi": 110})
INK, INK2, WALL, DIV = "#191919", "#666666", "#bdbdbd", "#3d3d3d"
SPEED_CMAP = LinearSegmentedColormap.from_list("speed", ["#cfe3fa", "#257de0", "#0b2e59"])
DENS_CMAP = LinearSegmentedColormap.from_list("dens", ["#ffffff", "#9cc5f2", "#257de0", "#0b2e59"])
XLIM, YLIM = (-0.3, C.ROOM_W + C.WALL_T + C.HALL_LEN + 0.3), (-0.3, C.ROOM_H + 0.3)
DT = C.SIM_DT * C.RECORD_EVERY


def save(fig, name):
    C.FIG_DIR.mkdir(exist_ok=True, parents=True)
    fig.savefig(C.FIG_DIR / f"{name}.pdf", bbox_inches="tight")
    fig.savefig(C.FIG_DIR / f"{name}.png", bbox_inches="tight")
    plt.close(fig)


def draw_layout(ax, cond, sink=True, spawn=False):
    w = G.walkable("none")
    minx, miny, maxx, maxy = w.bounds
    ax.add_patch(MplPolygon([(minx - 0.3, miny - 0.3), (maxx + 0.3, miny - 0.3), (maxx + 0.3, maxy + 0.3),
                             (minx - 0.3, maxy + 0.3)], closed=True, fc=WALL, ec="none", zorder=0))
    ax.add_patch(MplPolygon(np.asarray(w.exterior.coords), closed=True, fc="white", ec=INK, lw=0.8, zorder=1))
    if spawn:
        x0, y0, x1, y1 = C.SPAWN_BOX
        ax.add_patch(MplPolygon([(x0, y0), (x1, y0), (x1, y1), (x0, y1)], fc="#257de0", alpha=0.07,
                                ec="#257de0", lw=0.6, ls="--", zorder=1))
    if sink:
        s = G.sink()
        ax.add_patch(MplPolygon(np.asarray(s.exterior.coords), fc="#00b894", alpha=0.18, ec="none", zorder=1))
    d = G.divider(cond)
    if d is not None:
        ax.add_patch(MplPolygon(np.asarray(d.exterior.coords), fc=DIV, ec=INK, lw=0.6, zorder=5))
    ax.set_xlim(*XLIM); ax.set_ylim(*YLIM); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def overlay_walls(ax, cond):
    from matplotlib.path import Path
    from matplotlib.patches import PathPatch
    from shapely.geometry import box
    w = G.walkable(cond)
    minx, miny, maxx, maxy = w.bounds
    outer = box(minx - 5, miny - 5, maxx + 5, maxy + 5)
    verts, codes = [], []
    for ring in [outer.exterior, w.exterior] + list(w.interiors):
        xy = np.asarray(ring.coords)
        verts += xy.tolist(); codes += [Path.MOVETO] + [Path.LINETO] * (len(xy) - 2) + [Path.CLOSEPOLY]
    ax.add_patch(PathPatch(Path(verts, codes), fc=WALL, ec="none", zorder=4))
    ax.add_patch(MplPolygon(np.asarray(w.exterior.coords), closed=True, fc="none", ec=INK, lw=0.8, zorder=5))
    d = G.divider(cond)
    if d is not None:
        ax.add_patch(MplPolygon(np.asarray(d.exterior.coords), fc=DIV, ec=INK, lw=0.6, zorder=6))


def load(cond, runs=None):
    df = pd.read_parquet(C.DATA_DIR / "sim" / f"{cond}.parquet")
    return df if runs is None else df[df.run.isin(runs)]


def add_speed(df):
    df = df.sort_values(["run", "id", "frame"]).copy()
    g = df.groupby(["run", "id"])
    dx = g.x.diff().fillna(0) ; dy = g.y.diff().fillna(0)
    df["speed"] = np.hypot(dx, dy) / DT
    df.loc[g.cumcount() == 0, "speed"] = np.nan
    df["speed"] = df.groupby(["run", "id"]).speed.bfill()
    return df


def fig_layouts():
    fig, axes = plt.subplots(3, 3, figsize=(10, 6.4))
    for ax, cond in zip(axes.flat, C.CONDITIONS):
        draw_layout(ax, cond, spawn=True)
        ax.set_title(C.PRETTY[cond], color=INK)
    ax = axes.flat[0]
    ax.annotate("", xy=(C.ROOM_W + 0.25, C.EXIT_Y), xytext=(C.ROOM_W - 1.0, C.EXIT_Y - 2.6),
                arrowprops=dict(arrowstyle="->", color=INK2, lw=0.8))
    ax.text(C.ROOM_W - 1.1, C.EXIT_Y - 3.3, f"bottleneck {C.EXIT_WIDTH:.1f} m", fontsize=7, color=INK2, ha="right")
    ax.text(3.2, 5.0, "spawn area", fontsize=7, color="#257de0", ha="center", va="center")
    ax.text(16.25, 5.0, "sink", fontsize=7, color="#007a62", ha="center", va="center", rotation=90)
    fig.suptitle(f"Simulation layouts: all dividers have area {C.DIVIDER_AREA:.1f} m² and share the centroid "
                 f"({C.DIVIDER_CENTER[0]:.0f}, {C.DIVIDER_CENTER[1]:.0f}) m", y=1.0, color=INK)
    fig.tight_layout()
    save(fig, "sim_layouts")

    fig, axes = plt.subplots(1, 8, figsize=(10, 1.9))
    for ax, cond in zip(axes, C.CONDITIONS[1:]):
        d = G.divider(cond); x0, y0, x1, y1 = d.bounds
        ax.add_patch(MplPolygon(np.asarray(d.exterior.coords), fc=DIV, ec=INK, lw=0.6))
        ax.annotate("", xy=(C.ROOM_W - 0.6, C.EXIT_Y), xytext=(6.4, C.EXIT_Y),
                    arrowprops=dict(arrowstyle="->", color="#257de0", lw=0.6, alpha=0.5), zorder=0)
        ax.set_xlim(6.6, 9.4); ax.set_ylim(3.6, 6.4); ax.set_aspect("equal"); ax.axis("off")
        ax.set_title(f"{C.PRETTY[cond]}\n{x1-x0:.2f} × {y1-y0:.2f} m", fontsize=7.5, color=INK)
    fig.suptitle("Divider shapes (walking direction →, depth × frontal width)", fontsize=9, y=1.08, color=INK)
    save(fig, "sim_divider_shapes")


def fig_snapshots(run=0, times=(10, 25, 40)):
    fig, axes = plt.subplots(len(C.CONDITIONS), len(times), figsize=(9, 15))
    for i, cond in enumerate(C.CONDITIONS):
        df = add_speed(load(cond, [run]))
        for j, t in enumerate(times):
            ax = axes[i, j]
            draw_layout(ax, cond)
            f = df[df.frame == int(round(t / DT))]
            pc = PatchCollection([Circle((x, y), C.AGENT_RADIUS) for x, y in zip(f.x, f.y)],
                                 cmap=SPEED_CMAP, ec="white", lw=0.2, zorder=6)
            pc.set_array(np.clip(f.speed.to_numpy(), 0, 1.8)); pc.set_clim(0, 1.8)
            ax.add_collection(pc)
            if i == 0:
                ax.set_title(f"t = {t} s", color=INK)
            if j == 0:
                ax.set_ylabel(C.PRETTY[cond], color=INK, fontsize=8)
                ax.yaxis.set_visible(True); ax.set_yticks([])
            ax.text(XLIM[1] - 0.2, YLIM[1] - 0.6, f"{len(f)} in domain", ha="right", fontsize=6.5, color=INK2)
    cb = fig.colorbar(pc, ax=axes, orientation="horizontal", fraction=0.015, pad=0.01, aspect=50)
    cb.set_label("walking speed (m/s)")
    save(fig, "sim_snapshots")


def fig_density_speed():
    res = 0.25
    xb = np.arange(XLIM[0], XLIM[1] + res, res); yb = np.arange(YLIM[0], YLIM[1] + res, res)
    dens, spd = {}, {}
    for cond in C.CONDITIONS:
        df = add_speed(load(cond))
        nframes = df.groupby("run").frame.nunique().sum()
        H, _, _ = np.histogram2d(df.x, df.y, [xb, yb])
        S, _, _ = np.histogram2d(df.x, df.y, [xb, yb], weights=df.speed.fillna(0))
        dens[cond] = (H / nframes / res ** 2).T
        with np.errstate(invalid="ignore", divide="ignore"):
            spd[cond] = np.where(H > 20, S / H, np.nan).T
    for name, maps, cmap, vmax, label in [
            ("sim_density_maps", dens, DENS_CMAP, max(np.nanpercentile(m, 99.8) for m in dens.values()), "mean density (persons/m²)"),
            ("sim_speed_maps", spd, SPEED_CMAP, 1.6, "mean speed (m/s)")]:
        fig, axes = plt.subplots(3, 3, figsize=(10.5, 6.6))
        for ax, cond in zip(axes.flat, C.CONDITIONS):
            draw_layout(ax, cond, sink=False)
            im = ax.pcolormesh(xb, yb, np.ma.masked_invalid(maps[cond]), cmap=cmap, vmin=0, vmax=vmax,
                               zorder=2, shading="flat")
            overlay_walls(ax, cond)
            ax.set_title(C.PRETTY[cond], color=INK)
        cb = fig.colorbar(im, ax=axes, fraction=0.02, pad=0.01); cb.set_label(label)
        fig.suptitle(f"{label.split('(')[0].strip().capitalize()}, pooled over {C.RUNS_PER_CONDITION} runs per layout",
                     color=INK)
        save(fig, name)
        fig, axes = plt.subplots(3, 3, figsize=(8, 7.2))
        for ax, cond in zip(axes.flat, C.CONDITIONS):
            draw_layout(ax, cond, sink=False)
            im = ax.pcolormesh(xb, yb, np.ma.masked_invalid(maps[cond]), cmap=cmap, vmin=0, vmax=vmax,
                               zorder=2, shading="flat")
            overlay_walls(ax, cond)
            ax.set_xlim(5.0, 12.5); ax.set_ylim(1.5, 8.5); ax.set_title(C.PRETTY[cond], color=INK)
        cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.01); cb.set_label(label)
        save(fig, name + "_zoom")


def fig_evacuation():
    summ = pd.read_csv(C.DATA_DIR / "sim" / "summary.csv")
    order = C.CONDITIONS
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for ax, col, lab in [(axes[0], "t_last", "time last person passes bottleneck (s)"),
                         (axes[1], "flow", "mean bottleneck flow (persons/s)")]:
        vals = [summ.loc[summ.condition == c, col].to_numpy() for c in order]
        bp = ax.boxplot(vals, vert=False, widths=0.55, patch_artist=True, showfliers=False,
                        medianprops=dict(color=INK, lw=1.2), whiskerprops=dict(color=INK2, lw=0.8),
                        capprops=dict(color=INK2, lw=0.8))
        for k, b in enumerate(bp["boxes"]):
            b.set(facecolor="#bdbdbd" if order[k] == "none" else "#9cc5f2", edgecolor=INK2, lw=0.6)
        rng = np.random.default_rng(0)
        for k, v in enumerate(vals):
            ax.scatter(v, k + 1 + rng.uniform(-0.18, 0.18, len(v)), s=4, color="#257de0", alpha=0.45, lw=0, zorder=3)
        ax.set_yticks(range(1, len(order) + 1), [C.PRETTY[c] for c in order])
        ax.invert_yaxis(); ax.set_xlabel(lab); ax.grid(axis="x", color="#e6e6e6", lw=0.6); ax.set_axisbelow(True)
    axes[1].set_yticklabels([])
    fig.suptitle(f"Crowd outcomes per layout ({C.RUNS_PER_CONDITION} runs, {C.N_AGENTS} agents each)", color=INK)
    fig.tight_layout()
    save(fig, "sim_evacuation")


def _render(cond, df, ax, title=True):
    draw_layout(ax, cond)
    pc = PatchCollection([], cmap=SPEED_CMAP, ec="white", lw=0.2, zorder=6)
    pc.set_clim(0, 1.8); ax.add_collection(pc)
    txt = ax.text(0.3, C.ROOM_H - 0.3, "", fontsize=7.5, color=INK, va="top")
    if title:
        ax.set_title(C.PRETTY[cond], color=INK)
    frames = {f: g for f, g in df.groupby("frame")}

    def update(f):
        g = frames.get(f)
        if g is None:
            pc.set_paths([]); return pc, txt
        pc.set_paths([Circle((x, y), C.AGENT_RADIUS) for x, y in zip(g.x, g.y)])
        pc.set_array(np.clip(g.speed.fillna(0).to_numpy(), 0, 1.8))
        txt.set_text(f"t = {f * DT:5.1f} s   n = {len(g)}")
        return pc, txt
    return update


def video_one(cond, run=0, fps=20, step=1):
    df = add_speed(load(cond, [run]))
    fig, ax = plt.subplots(figsize=(8, 3.9))
    upd = _render(cond, df, ax)
    sm = plt.cm.ScalarMappable(cmap=SPEED_CMAP, norm=plt.Normalize(0, 1.8))
    fig.colorbar(sm, ax=ax, fraction=0.025, pad=0.01).set_label("speed (m/s)")
    fig.tight_layout()
    frames = range(0, df.frame.max() + 1, step)
    ani = animation.FuncAnimation(fig, upd, frames=frames, blit=False)
    C.VID_DIR.mkdir(exist_ok=True, parents=True)
    ani.save(C.VID_DIR / f"{cond}.mp4", writer=animation.FFMpegWriter(fps=fps, bitrate=2500,
             extra_args=["-pix_fmt", "yuv420p"]), dpi=150)
    plt.close(fig)
    return cond


def video_mosaic(run=0, fps=20):
    dfs = {c: add_speed(load(c, [run])) for c in C.CONDITIONS}
    fig, axes = plt.subplots(3, 3, figsize=(11, 6.9))
    ups = [_render(c, dfs[c], ax) for c, ax in zip(C.CONDITIONS, axes.flat)]
    fig.suptitle(f"Same initial crowd (run {run}), {C.N_AGENTS} agents, playback 2× real time", color=INK)
    fig.tight_layout()
    fmax = max(d.frame.max() for d in dfs.values())
    ani = animation.FuncAnimation(fig, lambda f: [u(f) for u in ups], frames=range(0, fmax + 1), blit=False)
    ani.save(C.VID_DIR / "all_conditions.mp4", writer=animation.FFMpegWriter(
        fps=fps, bitrate=5000, extra_args=["-pix_fmt", "yuv420p"]), dpi=130)
    plt.close(fig)


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else "figures"
    if what == "figures":
        fig_layouts(); fig_evacuation(); fig_snapshots(); fig_density_speed()
    elif what == "videos":
        with Pool(5) as p:
            print(p.map(video_one, C.CONDITIONS))
        video_mosaic()
