# Divider Shape and Five-Second Crowd-Motion Forecasting

**Amine Sadik** · Oregon State University

A simulation study of how the shape of a divider placed in front of a bottleneck exit affects the predictability of crowd motion. A 120-person crowd evacuates a room through a 1 m exit in nine layouts: eight dividers of equal area and position, plus a no-divider control. A scene-aware transformer then forecasts where each person will be 5 s later from 3.5 s of observed motion. The study asks two questions: how much the divider's shape changes forecast accuracy, and how much the forecaster gains from being shown the divider.

[Read the technical report (PDF)](<assets/report.pdf>)

<p align="center">
  <img src="assets/simulation_preview.gif" alt="The same crowd evacuating all nine layouts side by side" width="640">
</p>

The same initial crowd runs through every layout at 2× real time, and agents are coloured by speed. Full-resolution MP4s can be generated with `python -m crowdsim.viz_sim videos`.

## Study design

<p align="center">
  <img src="assets/figures/sim_layouts.png" alt="The nine simulation layouts: a no-divider control and eight divider shapes in front of the bottleneck" width="640">
</p>

The room is 10 × 10 m and the crowd walks in $+x$ toward a bottleneck 1.0 m wide and 0.5 m long. Behind it, a 6 × 6 m outer hall keeps people tracked for about 5 s after they pass, so forecasts near the exit have full ground truth. **Every divider has area 1.0 m² and centroid (8, 5) m**, 2 m in front of the exit, so the layouts differ only in shape:

| Divider | Shape and orientation |
| --- | --- |
| Star | Regular five-point star, one tip toward the crowd |
| Lateral rectangle | 0.5 × 2.0 m, long axis across the flow |
| Longitudinal rectangle | 2.0 × 0.5 m, long axis along the flow |
| Circle | — |
| Ellipse | 2:1, major axis across the flow |
| Triangle | Equilateral, apex toward the crowd |
| Trapezoid | Isosceles, 1.5 m side toward the crowd, 0.5 m side toward the exit |
| Square | — |

Each run spawns 120 agents of radius 0.2 m in $x\in[0.4,6]$ m, with desired speeds drawn from $\mathcal N(1.34,\,0.26)$ m/s and clipped to $[0.8,1.9]$ m/s. Run $k$ uses the **same spawn positions and speeds in all nine layouts**, so every layout is compared on identical crowds. Each layout is simulated 60 times (540 runs) with JuPedSim 1.4.2 and split by run into 42 training, 6 validation and 12 test runs.

Motion follows the Social Force Model ($\tau=0.5$ s, $A=2000$ N, $B=0.08$ m, $k=1.2\cdot10^5$, $\kappa=2.4\cdot10^5$, wall strength $A_w=3000$ N, time step 0.005 s, recorded at 10 Hz). In a pilot study, the speed-based models (CFSM, CFSM v3 and AVM) gridlocked at this bottleneck, the GCFM let agents pass through walls, and the SFM with default wall strength pushed an agent through the wall in 2.4 % of runs. The adopted setting produced no gridlock and no wall penetration in all 540 runs. Its control flow of 1.92 persons/s matches laboratory bottleneck measurements of about 1.9 persons/s/m.

## Forecasting task

Trajectories are resampled every 0.5 s. A forecast issued at time $t$ sees the 8 positions from $t-3.5$ s to $t$ and predicts the 10 positions from $t+0.5$ s to $t+5$ s. Let $\mathbf r(t)$ be a person's true position and $\hat{\mathbf r}(t)$ the forecast. The primary metric is the final displacement error 5 s ahead, and the average displacement error covers all 10 steps:

$$
\mathrm{FDE}_{5\,\mathrm s}=\lVert\hat{\mathbf r}(t+5)-\mathbf r(t+5)\rVert,\qquad
\mathrm{ADE}=\frac{1}{10}\sum_{k=1}^{10}\lVert\hat{\mathbf r}(t+0.5k)-\mathbf r(t+0.5k)\rVert .
$$

A divider can slow the crowd, which shortens how far people walk and makes raw error look small. Layouts are therefore also compared by the error relative to the true 5 s displacement $D=\lVert\mathbf r(t+5)-\mathbf r(t)\rVert$, and by the skill relative to a constant-velocity forecast:

$$
\frac{\overline{\mathrm{FDE}}_{5\,\mathrm s}}{\overline{D}},\qquad
\mathrm{skill}=1-\frac{\overline{\mathrm{FDE}}_{5\,\mathrm s}}{\overline{\mathrm{FDE}}_{5\,\mathrm s}^{\,\mathrm{CV}}},\qquad
\hat{\mathbf r}_{\mathrm{CV}}(t+\tau)=\mathbf r(t)+\tau\,\frac{\mathbf r(t)-\mathbf r(t-1)}{1\ \mathrm s}.
$$

Bars denote means over test windows. The **near-divider** region contains forecasts issued while the person is within 1.5 m of the divider boundary. For the control, the footprint of the 1 m² square at the same centroid is used.

## Models

The **scene-aware social transformer (SST)**, with 1.18 M parameters, is one pre-LN transformer encoder (4 layers, width 128, 4 heads) over four kinds of tokens. A CLS token carries the absolute position. Eight history tokens hold the person's relative positions and velocities. Up to 16 neighbour tokens hold the 3.5 s tracks of people within 4 m. Sixteen scene tokens come from a CNN over a 64 × 64 occupancy patch (9.6 m wide, 0.15 m per pixel) centred on the person. The CLS output predicts all 10 future displacements at once.

To measure the value of geometry, the same network is trained twice. Both versions see the room walls and the bottleneck. Only the **geometry-aware** version's occupancy patch also contains the divider, so any difference between the two isolates the value of seeing it.

| Model | Inputs |
| --- | --- |
| Constant velocity | Last 1 s of the person's own track |
| LSTM | The person's own 3.5 s track (2-layer encoder–decoder, hidden size 128) |
| SST, geometry-blind | Own track, neighbours, walls and bottleneck |
| SST, geometry-aware | Own track, neighbours, walls, bottleneck and divider |

Training minimises ADE with AdamW (learning rate $10^{-3}$, weight decay 0.05), 3 % warm-up and cosine decay, batch size 512, and 12 epochs of 300 k samples. Because every layout is mirror-symmetric about the exit axis, samples are mirrored at random. Each learned model is trained with 3 seeds, and reported errors average the per-window errors over seeds.

## Results

| Model | $\mathrm{FDE}_{5\,\mathrm s}$ (m) | ADE (m) | Miss rate ($\mathrm{FDE}>1$ m) |
| --- | ---: | ---: | ---: |
| Constant velocity | 1.365 | 0.652 | 38.6 % |
| LSTM | 0.553 | 0.305 | 12.4 % |
| SST, geometry-blind | 0.485 | 0.271 | 10.3 % |
| SST, geometry-aware | **0.478** | **0.268** | **10.2 %** |

Errors are pooled over 568,481 test windows. Neighbour context is worth far more than divider geometry: the SST cuts the LSTM's error by 13.6 %, but seeing the divider adds only 1.4 %.

<p align="center">
  <img src="assets/figures/res_fde_by_shape.png" alt="Five-second forecast error per divider shape for every model, over all windows and near the divider" width="720">
</p>

**Shape changes how predictable people are.** Across the 12 test crowds, a Friedman test gives $\chi^2=63.0$, $p\approx10^{-10}$ and Kendall's $W=0.66$. Rounded dividers (circle, ellipse) are as easy to forecast as no divider. Blunt, flat-faced dividers (square, trapezoid, lateral rectangle) are the only layouts significantly worse than the control. Their error is 0.03–0.05 m higher overall, and 0.07–0.08 m higher near the square and trapezoid.

<p align="center">
  <img src="assets/figures/res_fde_normalized.png" alt="Forecast error divided by the true five-second displacement, per divider shape" width="720">
</p>

**Raw error can mislead.** The longitudinal rectangle matches the circle in raw error (0.454 m) only because it slows the crowd: bottleneck flow drops from 1.92 to 1.67 persons/s, and people walk 14 % less in 5 s. Relative to distance walked, it is the hardest layout of all.

<p align="center">
  <img src="assets/figures/res_geometry_gain.png" alt="Percentage reduction in forecast error when the model sees the divider, with confidence intervals" width="720">
</p>

**Seeing the divider helps a little, in every layout.** The geometry-aware model's error is 0.7–2.4 % lower (about 3–12 mm), significant in all nine layouts and lower in all 27 paired seeds. Near the divider, the gain rises with the divider's perimeter and falls with its compactness $4\pi A/P^2$ (Spearman $\rho=\pm0.90$, $p=.002$, over 8 shapes, exploratory). Star, triangle and rectangles gain about 2 %, while circle and square gain about 0.7 %. The control also gains 2.4 %: a model that knows the path is clear does not have to hedge against an obstacle.

<p align="center">
  <img src="assets/figures/res_spatial_gain.png" alt="Map of where in the room geometry information reduces forecast error" width="560">
</p>

The gain is concentrated in the wake behind the divider, where the two streams rejoin and a model that cannot see the obstacle does not know where it ends. Blue cells mark positions where the geometry-aware model is more accurate.

Confidence intervals are 95 % cluster bootstraps over test runs (10,000 resamples), because windows from the same run are correlated. Comparisons use Wilcoxon signed-rank tests over the 12 test runs with Holm correction.

## Reading the result tables

The tables in `results/` are written by `crowdsim.analyze`. Each row is one model, region (`all` or `near_divider`) and layout.

| File | Contents |
| --- | --- |
| `table_main.csv` | Window count, true 5 s displacement, ADE, FDE with 95 % CI and seed SD, miss rate, FDE ÷ displacement, skill vs CV |
| `table_shape_effect.csv` | FDE difference from the control with Holm-corrected Wilcoxon $p$, plus the Friedman $\chi^2$, $p$ and Kendall's $W$ |
| `table_geometry_gain.csv` | Blind vs. aware FDE, gain in m and % with 95 % CI, runs improved, Wilcoxon $p$, and shape descriptors |
| `table_descriptor_correlation.csv` | Spearman $\rho$ and $p$ between each shape descriptor and the geometry gain or FDE |
| `seeds.json` | Number of seeds behind each model's results |

## Usage

From the repository root, use Python **3.11**. On macOS or Linux, create an environment and install the dependencies. JuPedSim is installed separately without its dependencies, because its GUI packages (PySide6, VTK) are not needed:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m pip install --no-deps jupedsim==1.4.2
```

Simulate the crowds and build the forecasting windows:

```bash
python -m crowdsim.simulate     # 540 runs     -> data/sim/*.parquet, summary.csv
python -m crowdsim.dataset      # windows      -> data/windows.npz
```

Train every model with 3 seeds, then run the analysis:

```bash
python -m crowdsim.train --model cv
for s in 0 1 2; do
  python -m crowdsim.train --model sst --geometry aware --seed $s
  python -m crowdsim.train --model sst --geometry blind --seed $s
  python -m crowdsim.train --model lstm --seed $s
done
python -m crowdsim.analyze      # -> results/*.csv, figures/res_*
```

Render the simulation figures and videos:

```bash
python -m crowdsim.viz_sim figures   # -> figures/sim_*
python -m crowdsim.viz_sim videos    # -> videos/*.mp4
```

| `crowdsim.train` option | Default | Meaning |
| --- | ---: | --- |
| `--model` | `sst` | `sst`, `lstm` or `cv` (constant velocity) |
| `--geometry` | `aware` | `aware` draws the divider in the SST's map; `blind` leaves it out |
| `--seed` | 0 | Random seed for this training run |
| `--epochs` | 12 | Number of training epochs |
| `--samples_per_epoch` | 300000 | Training samples drawn per epoch |
| `--lr`, `--wd` | 1e-3, 0.05 | AdamW learning rate and weight decay |
| `--layers`, `--d`, `--dropout` | 4, 128, 0.1 | Transformer depth, width and dropout |
| `--tag` | Unset | Output folder name under `runs/`; defaults to the model, geometry and seed |
| `--no_test` | Off | Skip test-set evaluation, for hyper-parameter search |

`crowdsim.simulate` also accepts `--runs` (runs per layout, default 60), `--workers` (parallel processes, default 8) and `--conditions` (a subset of layouts). Hyper-parameters were chosen on the validation split for the geometry-aware SST over learning rate $\in\{5\cdot10^{-4},10^{-3}\}$, layers $\in\{3,4\}$ and dropout $\in\{0,0.1\}$. All candidates were within 0.01 m of each other.

Every simulation and model setting is in `crowdsim/config.py`, and all random seeds are fixed (`BASE_SEED`). The folders `data/`, `runs/`, `figures/` and `videos/` are generated by these commands and are not part of the repository.

## License

MIT — see [`LICENSE`](LICENSE).
