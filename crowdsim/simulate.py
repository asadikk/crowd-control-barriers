from __future__ import annotations

import argparse
import time
from multiprocessing import Pool

import jupedsim as jps
import numpy as np
import pandas as pd

from . import config as C
from . import geometry as G


# Same spawn positions and speeds for a given run index in every layout.
def initial_crowd(run_idx: int):
    seed = C.BASE_SEED + run_idx
    pos = jps.distribute_by_number(polygon=G.spawn_area(), number_of_agents=C.N_AGENTS,
                                   distance_to_agents=2 * C.AGENT_RADIUS + 0.05, distance_to_polygon=0.25, seed=seed)
    rng = np.random.default_rng(seed)
    v0 = np.clip(rng.normal(C.DESIRED_SPEED_MEAN, C.DESIRED_SPEED_SD, C.N_AGENTS),
                 C.DESIRED_SPEED_MIN, C.DESIRED_SPEED_MAX)
    return pos, v0


def make_model(seed):
    m = C.PED_MODEL
    if m == "SFM":
        return jps.SocialForceModel()
    if m == "AVM":
        return jps.AnticipationVelocityModel(rng_seed=seed)
    if m == "CFSMV3":
        return jps.CollisionFreeSpeedModelV3()
    if m == "GCFM":
        return jps.GeneralizedCentrifugalForceModel()
    return jps.CollisionFreeSpeedModel()


def agent_params(p, v, journey, stage):
    m = C.PED_MODEL
    if m == "SFM":
        return jps.SocialForceModelAgentParameters(position=p, desired_speed=v, radius=C.AGENT_RADIUS,
                                                   reaction_time=C.REACTION_TIME, obstacle_scale=C.OBSTACLE_SCALE, journey_id=journey, stage_id=stage)
    if m == "GCFM":
        return jps.GeneralizedCentrifugalForceModelAgentParameters(position=p, desired_speed=v, tau=C.REACTION_TIME,
                                                                   journey_id=journey, stage_id=stage)
    cls = {"AVM": jps.AnticipationVelocityModelAgentParameters,
           "CFSMV3": jps.CollisionFreeSpeedModelV3AgentParameters}.get(m, jps.CollisionFreeSpeedModelAgentParameters)
    return cls(position=p, desired_speed=v, radius=C.AGENT_RADIUS, time_gap=C.TIME_GAP,
               journey_id=journey, stage_id=stage)


def run_one(condition: str, run_idx: int) -> tuple[pd.DataFrame, dict]:
    seed = C.BASE_SEED + run_idx
    sim = jps.Simulation(model=make_model(seed), geometry=G.walkable(condition), dt=C.SIM_DT)
    exit_id = sim.add_exit_stage(G.sink())
    journey = sim.add_journey(jps.JourneyDescription([exit_id]))
    pos, v0 = initial_crowd(run_idx)
    for p, v in zip(pos, v0):
        sim.add_agent(agent_params(p, float(v), journey, exit_id))

    rows = []
    max_iter = int(C.MAX_SIM_TIME / C.SIM_DT)
    while sim.agent_count() > 0 and sim.iteration_count() < max_iter:
        if sim.iteration_count() % C.RECORD_EVERY == 0:
            f = sim.iteration_count() // C.RECORD_EVERY
            for a in sim.agents():
                rows.append((f, a.id, a.position[0], a.position[1]))
        sim.iterate()
    df = pd.DataFrame(rows, columns=["frame", "id", "x", "y"]).astype(
        {"frame": "int32", "id": "int32", "x": "float32", "y": "float32"})
    df.insert(0, "run", np.int16(run_idx))

    dt_rec = C.SIM_DT * C.RECORD_EVERY
    crossed = df[df.x >= C.ROOM_W].groupby("id").frame.min() * dt_rec
    meta = dict(condition=condition, run=run_idx, sim_time=sim.elapsed_time(),
                remaining=sim.agent_count(), n_crossed=len(crossed),
                t_first=crossed.min(), t_last=crossed.max(),
                flow=(len(crossed) - 1) / (crossed.max() - crossed.min()) if len(crossed) > 1 else np.nan)
    return df, meta


def _job(args):
    cond, r = args
    t = time.time()
    try:
        df, meta = run_one(cond, r)
    except RuntimeError as e:  # agent pushed outside the geometry
        return cond, None, dict(condition=cond, run=r, error=str(e))
    meta["wall_s"] = time.time() - t
    return cond, df, meta


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=int, default=C.RUNS_PER_CONDITION)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--conditions", nargs="*", default=C.CONDITIONS)
    a = ap.parse_args()
    out = C.DATA_DIR / "sim"
    out.mkdir(parents=True, exist_ok=True)
    jobs = [(c, r) for c in a.conditions for r in range(a.runs)]
    per_cond, metas = {c: [] for c in a.conditions}, []
    with Pool(a.workers) as pool:
        for i, (cond, df, meta) in enumerate(pool.imap_unordered(_job, jobs), 1):
            if df is not None:
                per_cond[cond].append(df)
            metas.append(meta)
            if i % 20 == 0 or i == len(jobs):
                print(f"{i}/{len(jobs)} done", flush=True)
    for cond, dfs in per_cond.items():
        pd.concat(dfs).sort_values(["run", "frame", "id"]).to_parquet(
            out / f"{cond}.parquet", compression="zstd", index=False)
    summ = pd.DataFrame(metas).sort_values(["condition", "run"])
    summ.to_csv(out / "summary.csv", index=False)
    print(summ.groupby("condition")[["sim_time", "remaining", "flow", "t_last", "wall_s"]].agg(["mean", "std"]).round(2))


if __name__ == "__main__":
    main()
