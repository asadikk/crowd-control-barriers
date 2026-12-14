from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data"
FIG_DIR = ROOT / "figures"
VID_DIR = ROOT / "videos"
RUNS_DIR = ROOT / "runs"

ROOM_W, ROOM_H = 10.0, 10.0
EXIT_WIDTH = 1.0
EXIT_Y = ROOM_H / 2.0
WALL_T = 0.5
HALL_LEN, HALL_H = 6.0, 6.0
SINK_LEN = 0.5
DIVIDER_AREA = 1.0
DIVIDER_CENTER = (ROOM_W - 2.0, EXIT_Y)
SPAWN_BOX = (0.4, 0.4, 6.0, ROOM_H - 0.4)

CONDITIONS = [
    "none", "star", "lateral_rectangle", "longitudinal_rectangle",
    "circle", "ellipse", "triangle", "trapezoid", "square",
]
PRETTY = {
    "none": "No divider (control)", "star": "Star",
    "lateral_rectangle": "Lateral rectangle", "longitudinal_rectangle": "Longitudinal rectangle",
    "circle": "Circle", "ellipse": "Ellipse", "triangle": "Triangle",
    "trapezoid": "Trapezoid", "square": "Square",
}

N_AGENTS = 120
SIM_DT = 0.005  # at 0.01 crowd pressure pushed agents through walls
RECORD_DT = 0.1
RECORD_EVERY = int(round(RECORD_DT / SIM_DT))
MAX_SIM_TIME = 300.0
DESIRED_SPEED_MEAN, DESIRED_SPEED_SD = 1.34, 0.26  # Weidmann 1993
DESIRED_SPEED_MIN, DESIRED_SPEED_MAX = 0.8, 1.9
AGENT_RADIUS = 0.2
PED_MODEL = "SFM"  # CFSM, CFSMV3 and AVM all gridlock at this bottleneck
REACTION_TIME = 0.5
OBSTACLE_SCALE = 3000.0  # 2000 lets agents through walls, 5000+ jams the exit
TIME_GAP = 0.5
RUNS_PER_CONDITION = 60
SPLIT = {"train": 42, "val": 6, "test": 12}
BASE_SEED = 20261128

SAMPLE_DT = 0.5
OBS_LEN = 8  # 3.5 s of history
PRED_LEN = 10  # 5 s ahead
MAX_NEIGHBORS = 16
NEIGHBOR_RADIUS = 4.0
MAP_RES = 0.05
PATCH_SIZE = 64
PATCH_EXTENT = 9.6
TRAIN_STRIDE = 1.0
EVAL_STRIDE = 0.5
NEAR_DIVIDER_DIST = 1.5
