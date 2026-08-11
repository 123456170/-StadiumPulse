"""
StadiumPulse — Multi-Camera Crowd-Surge & Bottleneck Prediction (Live Demo)
============================================================================
Self-contained Streamlit simulation of:
  1. Multi-camera feeds with a person-detection + density-estimation pipeline
  2. A zone graph (gates / concourses / stairwells) with learned flow-weighted edges
  3. A spatio-temporal forecasting model predicting per-zone density 3-10 min ahead
  4. An agent-based pedestrian-flow simulator that ranks candidate gate actions
  5. A live dashboard: camera grid with detection boxes + heat overlay,
     venue heat map, forecast trend, and recommended actions

Everything here is synthetic / simulated so it runs instantly with no API
keys, no model downloads, and no external video files.
"""

import time
import math
import random
from collections import deque, defaultdict
from dataclasses import dataclass, field

import numpy as np
import streamlit as st
from PIL import Image, ImageDraw, ImageFont
import cv2

# ──────────────────────────────────────────────────────────────────────────
# Page config
# ──────────────────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="StadiumPulse — Live Crowd-Surge Prediction",
    page_icon="🏟️",
    layout="wide",
)

DANGER_THRESHOLD = 78     # density score (0-100) that counts as "surge risk"
WARN_THRESHOLD = 60
FORECAST_HORIZON_MIN = (3, 10)

# ──────────────────────────────────────────────────────────────────────────
# 1. VENUE GRAPH — zones + flow-weighted edges
# ──────────────────────────────────────────────────────────────────────────
ZONES = [
    # id, label, kind, (x, y) normalized position for the SVG-style map
    ("gate_a", "Gate A", "gate", (0.06, 0.50)),
    ("gate_b", "Gate B", "gate", (0.50, 0.06)),
    ("gate_c", "Gate C", "gate", (0.94, 0.50)),
    ("gate_d", "Gate D", "gate", (0.50, 0.94)),
    ("concourse_n", "North Concourse", "concourse", (0.50, 0.22)),
    ("concourse_s", "South Concourse", "concourse", (0.50, 0.78)),
    ("concourse_w", "West Concourse", "concourse", (0.22, 0.50)),
    ("concourse_e", "East Concourse", "concourse", (0.78, 0.50)),
    ("stair_1", "Stairwell 1", "stairwell", (0.35, 0.35)),
    ("stair_2", "Stairwell 2", "stairwell", (0.65, 0.35)),
    ("stair_3", "Stairwell 3", "stairwell", (0.65, 0.65)),
    ("stair_4", "Stairwell 4", "stairwell", (0.35, 0.65)),
]
ZONE_IDS = [z[0] for z in ZONES]
ZONE_LABEL = {z[0]: z[1] for z in ZONES}
ZONE_KIND = {z[0]: z[2] for z in ZONES}
ZONE_POS = {z[0]: z[3] for z in ZONES}

EDGES = [
    ("gate_a", "concourse_w"), ("gate_b", "concourse_n"),
    ("gate_c", "concourse_e"), ("gate_d", "concourse_s"),
    ("concourse_w", "stair_1"), ("concourse_w", "stair_4"),
    ("concourse_n", "stair_1"), ("concourse_n", "stair_2"),
    ("concourse_e", "stair_2"), ("concourse_e", "stair_3"),
    ("concourse_s", "stair_3"), ("concourse_s", "stair_4"),
    ("stair_1", "stair_2"), ("stair_2", "stair_3"),
    ("stair_3", "stair_4"), ("stair_4", "stair_1"),
]

# 4 cameras cover 4 concourse zones (this is what the video grid shows)
CAMERA_ZONES = ["concourse_n", "concourse_e", "concourse_s", "concourse_w"]
CAMERA_LABELS = {
    "concourse_n": "CAM-01 · North Concourse",
    "concourse_e": "CAM-02 · East Concourse",
    "concourse_s": "CAM-03 · South Concourse",
    "concourse_w": "CAM-04 · West Concourse",
}


class FlowGraph:
    """Zone graph with continuously-updated, learned flow-weighted edges."""

    def __init__(self):
        self.edge_weight = {}
        for a, b in EDGES:
            w = random.uniform(0.3, 0.6)
            self.edge_weight[(a, b)] = w
            self.edge_weight[(b, a)] = w
        self.adj = defaultdict(list)
        for a, b in EDGES:
            self.adj[a].append(b)
            self.adj[b].append(a)

    def update_from_counts(self, density_now, density_prev):
        """Online update: edges connecting two rising zones get reinforced
        (a simple Hebbian-style learning rule standing in for a trained GNN
        edge-weight regressor)."""
        for (a, b) in list(self.edge_weight.keys()):
            da = density_now.get(a, 0) - density_prev.get(a, 0)
            db = density_now.get(b, 0) - density_prev.get(b, 0)
            delta = 0.01 * (da + db) / 100.0
            w = self.edge_weight[(a, b)]
            w = float(np.clip(w + delta + random.uniform(-0.004, 0.004), 0.05, 0.95))
            self.edge_weight[(a, b)] = w


# ──────────────────────────────────────────────────────────────────────────
# 2. SIMULATED CAMERA FEED + DETECTION/DENSITY PIPELINE
# ──────────────────────────────────────────────────────────────────────────
@dataclass
class Pedestrian:
    x: float
    y: float
    vx: float
    vy: float
    r: int
    color: tuple


class CameraFeed:
    """Generates a synthetic, endlessly-looping concourse scene with moving
    'pedestrians' (the video), then runs a simulated person-detector
    (bounding boxes) + density estimator (heat overlay) over each frame —
    standing in for a YOLO-style detector + density CNN in production."""

    W, H = 480, 270

    def __init__(self, zone_id, seed):
        self.zone_id = zone_id
        self.rng = random.Random(seed)
        self.people = []
        self.t = 0.0
        base_n = self.rng.randint(14, 22)
        for _ in range(base_n):
            self._spawn()
        self.target_n = base_n

    def _spawn(self):
        edge = self.rng.choice(["L", "R"])
        y = self.rng.uniform(0.15, 0.95) * self.H
        x = 0 if edge == "L" else self.W
        vx = self.rng.uniform(0.6, 1.6) * (1 if edge == "L" else -1)
        vy = self.rng.uniform(-0.25, 0.25)
        r = self.rng.randint(5, 8)
        shirt = self.rng.choice(
            [(220, 60, 60), (60, 120, 220), (230, 200, 60),
             (60, 200, 120), (230, 230, 230), (150, 90, 200)]
        )
        self.people.append(Pedestrian(x, y, vx, vy, r, shirt))

    def set_target_density(self, target_n):
        self.target_n = int(target_n)

    def step(self):
        self.t += 1
        # gently move population toward target_n (surge / relief)
        if len(self.people) < self.target_n and self.rng.random() < 0.9:
            self._spawn()
        elif len(self.people) > self.target_n and self.people and self.rng.random() < 0.5:
            self.people.pop(self.rng.randrange(len(self.people)))

        for p in self.people:
            p.x += p.vx
            p.y += p.vy
            if p.y < 10 or p.y > self.H - 10:
                p.vy *= -1
            p.y += self.rng.uniform(-0.15, 0.15)
        self.people = [p for p in self.people if -20 <= p.x <= self.W + 20]

    def render_frame(self, density_score, crowded_state):
        """Draw the base scene (video), then overlay detector boxes + a
        density heatmap — this composite IS the 'live video' feed."""
        img = Image.new("RGB", (self.W, self.H), (24, 27, 34))
        draw = ImageDraw.Draw(img, "RGBA")

        # floor / concourse perspective lines (fake stadium concourse look)
        for i in range(6):
            shade = 34 + i * 3
            draw.rectangle(
                [0, self.H * 0.55 + i * 6, self.W, self.H * 0.55 + i * 6 + 6],
                fill=(shade, shade, shade + 4, 255),
            )
        draw.rectangle([0, 0, self.W, self.H * 0.55], fill=(40, 44, 54, 255))
        for lx in range(0, self.W, 60):
            draw.line([(lx, 0), (lx, self.H * 0.55)], fill=(50, 55, 68, 255), width=2)

        # ---- density heatmap overlay (rendered under people, over floor) ----
        heat = self._density_heatmap()
        img = Image.alpha_composite(img.convert("RGBA"), heat).convert("RGB")
        draw = ImageDraw.Draw(img, "RGBA")

        # ---- pedestrians (the moving "video") ----
        for p in self.people:
            draw.ellipse(
                [p.x - p.r, p.y - p.r * 1.6, p.x + p.r, p.y + p.r * 0.6],
                fill=p.color + (255,),
            )
            draw.ellipse(
                [p.x - p.r * 0.6, p.y - p.r * 2.3, p.x + p.r * 0.6, p.y - p.r * 1.1],
                fill=(235, 205, 175, 255),
            )

        # ---- simulated detector bounding boxes ----
        for p in self.people:
            x0, y0 = p.x - p.r * 1.3, p.y - p.r * 2.4
            x1, y1 = p.x + p.r * 1.3, p.y + p.r * 0.8
            box_color = (255, 70, 70) if crowded_state == "danger" else (
                255, 200, 60) if crowded_state == "warn" else (70, 230, 130)
            draw.rectangle([x0, y0, x1, y1], outline=box_color + (255,), width=1)

        # ---- HUD ----
        label = CAMERA_LABELS[self.zone_id]
        draw.rectangle([0, 0, self.W, 18], fill=(0, 0, 0, 140))
        draw.text((6, 4), f"{label}   LIVE", fill=(255, 255, 255, 255))
        draw.ellipse([self.W - 16, 5, self.W - 8, 13], fill=(255, 60, 60, 255))

        cnt_txt = f"people:{len(self.people):>3}   density:{density_score:5.1f}"
        draw.rectangle([0, self.H - 16, self.W, self.H], fill=(0, 0, 0, 140))
        state_color = {"ok": (110, 230, 150), "warn": (255, 205, 80),
                       "danger": (255, 90, 90)}[crowded_state]
        draw.text((6, self.H - 15), cnt_txt, fill=(255, 255, 255, 255))
        draw.ellipse([self.W - 16, self.H - 15, self.W - 6, self.H - 5],
                     fill=state_color + (255,))
        return np.array(img)

    def _density_heatmap(self):
        """Kernel-density style heat overlay computed from current detections
        — a lightweight stand-in for a CSRNet/MCNN density-estimation head."""
        grid = np.zeros((self.H // 6, self.W // 6), dtype=np.float32)
        for p in self.people:
            gx, gy = int(p.x // 6), int(p.y // 6)
            if 0 <= gy < grid.shape[0] and 0 <= gx < grid.shape[1]:
                grid[gy, gx] += 1.0
        grid = cv2.GaussianBlur(grid, (0, 0), sigmaX=1.6)
        if grid.max() > 0:
            grid = grid / grid.max()
        grid_up = cv2.resize(grid, (self.W, self.H), interpolation=cv2.INTER_CUBIC)
        grid_up = np.clip(grid_up, 0, 1)

        heat_rgba = np.zeros((self.H, self.W, 4), dtype=np.uint8)
        # blue -> yellow -> red colormap
        cmap = cv2.applyColorMap((grid_up * 255).astype(np.uint8), cv2.COLORMAP_JET)
        cmap = cv2.cvtColor(cmap, cv2.COLOR_BGR2RGB)
        alpha = (grid_up * 130).astype(np.uint8)
        heat_rgba[..., :3] = cmap
        heat_rgba[..., 3] = alpha
        return Image.fromarray(heat_rgba, mode="RGBA")

    def density_score(self):
        """0-100 density score from current detection count (proxy for
        people-per-sqm output of the density-estimation model)."""
        n = len(self.people)
        return float(np.clip((n / 34.0) * 100, 0, 100))


# ──────────────────────────────────────────────────────────────────────────
# 3. SPATIO-TEMPORAL FORECASTING (ST-GNN stand-in)
# ──────────────────────────────────────────────────────────────────────────
class STGNNForecaster:
    """Forecasts per-zone density 3-10 minutes ahead using the zone graph's
    flow-weighted edges to propagate neighbor trends — i.e. a lightweight,
    dependency-free approximation of a trained spatio-temporal GNN
    (temporal conv + graph attention message passing)."""

    def __init__(self, graph: FlowGraph):
        self.graph = graph

    def forecast(self, history: dict, minutes_ahead=6):
        """history: {zone_id: deque of recent density scores}"""
        preds = {}
        for z in ZONE_IDS:
            h = history.get(z)
            if not h or len(h) < 3:
                preds[z] = history[z][-1] if h else 20.0
                continue
            h_arr = np.array(h)
            # local trend (temporal conv proxy): slope of last N samples
            n = min(len(h_arr), 20)
            recent = h_arr[-n:]
            x = np.arange(n)
            slope = np.polyfit(x, recent, 1)[0] if n >= 2 else 0.0

            # neighbor influence (graph message passing proxy)
            neighbor_pull = 0.0
            wsum = 0.0
            for nb in self.graph.adj[z]:
                w = self.graph.edge_weight.get((z, nb), 0.2)
                nb_hist = history.get(nb)
                if nb_hist and len(nb_hist) >= 2:
                    nb_slope = nb_hist[-1] - nb_hist[-2]
                    neighbor_pull += w * nb_slope
                    wsum += w
            neighbor_term = (neighbor_pull / wsum) if wsum > 0 else 0.0

            level = recent[-1]
            projected = level + slope * minutes_ahead * 2.1 + neighbor_term * minutes_ahead * 1.4
            projected += np.random.normal(0, 1.2)  # model uncertainty
            preds[z] = float(np.clip(projected, 0, 100))
        return preds


# ──────────────────────────────────────────────────────────────────────────
# 4. AGENT-BASED FLOW SIMULATOR — evaluates candidate gate actions
# ──────────────────────────────────────────────────────────────────────────
def simulate_action(graph: FlowGraph, current_density: dict, target_zone: str, action: str):
    """Runs a fast discrete-time crowd-flow simulation (social-force-style
    agents redistributing across the zone graph) to estimate the risk
    reduction of a candidate action at target_zone."""
    density = dict(current_density)
    risk_before = density.get(target_zone, 0)

    # simple multi-step diffusion simulation across N candidate "agents"
    steps = 6
    for _ in range(steps):
        new_density = dict(density)
        for z in ZONE_IDS:
            neighbors = graph.adj[z]
            if not neighbors:
                continue
            outflow = 0.0
            for nb in neighbors:
                w = graph.edge_weight.get((z, nb), 0.2)
                capacity_factor = 1.0
                if action == "open_gate" and nb == target_zone:
                    capacity_factor = 1.6  # extra egress capacity
                if action == "close_stair" and nb == target_zone and ZONE_KIND[nb] == "stairwell":
                    capacity_factor = 0.0
                if action == "reroute_signage" and nb == target_zone:
                    capacity_factor = 1.25
                flow = density[z] * w * 0.05 * capacity_factor
                outflow += flow
                new_density[nb] = new_density.get(nb, 0) + flow
            new_density[z] = max(0, new_density[z] - outflow)
        density = new_density

    risk_after = density.get(target_zone, 0)
    reduction = max(0.0, risk_before - risk_after)
    return reduction, risk_after


ACTIONS = [
    ("open_gate", "Open adjacent gate early"),
    ("reroute_signage", "Activate dynamic reroute signage"),
    ("close_stair", "Temporarily meter stairwell access"),
]


def rank_actions(graph, current_density, target_zone):
    results = []
    for act_id, act_label in ACTIONS:
        reduction, risk_after = simulate_action(graph, current_density, target_zone, act_id)
        results.append({
            "action": act_label,
            "action_id": act_id,
            "risk_reduction": reduction,
            "projected_density": risk_after,
        })
    results.sort(key=lambda r: -r["risk_reduction"])
    return results


# ──────────────────────────────────────────────────────────────────────────
# STATE INITIALIZATION
# ──────────────────────────────────────────────────────────────────────────
def init_state():
    st.session_state.graph = FlowGraph()
    st.session_state.cams = {
        z: CameraFeed(z, seed=i) for i, z in enumerate(CAMERA_ZONES)
    }
    st.session_state.history = {z: deque(maxlen=180) for z in ZONE_IDS}
    st.session_state.density_now = {z: 25.0 for z in ZONE_IDS}
    st.session_state.tick = 0
    st.session_state.surge_zone = None
    st.session_state.surge_start_tick = None
    st.session_state.forecaster = STGNNForecaster(st.session_state.graph)
    st.session_state.event_log = deque(maxlen=30)
    st.session_state.running = True
    # a scripted "surge wave" so the demo reliably shows an escalation
    st.session_state.surge_script_zone = random.choice(CAMERA_ZONES)
    st.session_state.surge_script_tick = random.randint(25, 45)


if "graph" not in st.session_state:
    init_state()


def zone_state(score):
    if score >= DANGER_THRESHOLD:
        return "danger"
    if score >= WARN_THRESHOLD:
        return "warn"
    return "ok"


def advance_simulation():
    st.session_state.tick += 1
    tick = st.session_state.tick
    prev = dict(st.session_state.density_now)

    # drive camera-zone targets: baseline sway + scripted surge wave
    for z in CAMERA_ZONES:
        base = 22 + 10 * math.sin(tick / 14.0 + hash(z) % 5)
        surge_boost = 0.0
        if tick >= st.session_state.surge_script_tick and z == st.session_state.surge_script_zone:
            ramp = min(1.0, (tick - st.session_state.surge_script_tick) / 40.0)
            surge_boost = 55 * ramp
        target = np.clip(base + surge_boost + random.uniform(-3, 3), 6, 34)
        st.session_state.cams[z].set_target_density(target)
        st.session_state.cams[z].step()
        st.session_state.density_now[z] = st.session_state.cams[z].density_score()

    # propagate to non-camera zones (gates/stairwells) via graph diffusion
    for z in ZONE_IDS:
        if z in CAMERA_ZONES:
            continue
        neighbors = st.session_state.graph.adj[z]
        if neighbors:
            avg_nb = np.mean([st.session_state.density_now.get(n, 20) for n in neighbors])
        else:
            avg_nb = 20
        cur = st.session_state.density_now.get(z, 20)
        st.session_state.density_now[z] = float(np.clip(
            cur + 0.15 * (avg_nb - cur) + random.uniform(-1.5, 1.5), 0, 100))

    for z in ZONE_IDS:
        st.session_state.history[z].append(st.session_state.density_now[z])

    st.session_state.graph.update_from_counts(st.session_state.density_now, prev)

    # forecast + surge detection
    preds = st.session_state.forecaster.forecast(st.session_state.history, minutes_ahead=6)
    st.session_state.forecast = preds

    breaching = [(z, p) for z, p in preds.items() if p >= DANGER_THRESHOLD]
    if breaching:
        breaching.sort(key=lambda x: -x[1])
        new_zone = breaching[0][0]
        if st.session_state.surge_zone != new_zone:
            st.session_state.event_log.appendleft(
                f"t+{tick}s — Forecast breach: {ZONE_LABEL[new_zone]} projected "
                f"{breaching[0][1]:.0f}/100 within 6 min"
            )
        st.session_state.surge_zone = new_zone
    else:
        st.session_state.surge_zone = None


# ──────────────────────────────────────────────────────────────────────────
# RENDERING HELPERS
# ──────────────────────────────────────────────────────────────────────────
def density_color(score):
    if score >= DANGER_THRESHOLD:
        return "#ff4d4d"
    if score >= WARN_THRESHOLD:
        return "#ffb020"
    return "#37c26f"


def render_venue_svg(density_now, forecast, surge_zone):
    W, H = 560, 560
    parts = [f'<svg width="{W}" height="{H}" viewBox="0 0 {W} {H}" xmlns="http://www.w3.org/2000/svg">']
    parts.append(f'<rect x="0" y="0" width="{W}" height="{H}" fill="#12141b" rx="16"/>')
    parts.append(f'<circle cx="{W/2}" cy="{H/2}" r="130" fill="#1b1e29" stroke="#2a2e3d" stroke-width="2"/>')
    parts.append(f'<text x="{W/2}" y="{H/2}" fill="#4b5063" font-size="14" text-anchor="middle" font-family="monospace">FIELD OF PLAY</text>')

    for a, b in EDGES:
        ax, ay = ZONE_POS[a]; bx, by = ZONE_POS[b]
        w = st.session_state.graph.edge_weight.get((a, b), 0.2)
        parts.append(
            f'<line x1="{ax*W}" y1="{ay*H}" x2="{bx*W}" y2="{by*H}" '
            f'stroke="#3a3f52" stroke-width="{1+w*3:.1f}" opacity="0.55"/>'
        )

    for zid, label, kind, (nx, ny) in ZONES:
        score = density_now.get(zid, 20)
        pred = forecast.get(zid, score) if forecast else score
        color = density_color(score)
        radius = 16 if kind != "stairwell" else 11
        shape = "rect" if kind == "gate" else "circle"
        px, py = nx * W, ny * H

        if zid == surge_zone:
            parts.append(f'<circle cx="{px}" cy="{py}" r="{radius+14}" fill="{color}" opacity="0.25">'
                          f'<animate attributeName="r" values="{radius+8};{radius+22};{radius+8}" dur="1.4s" repeatCount="indefinite"/>'
                          f'<animate attributeName="opacity" values="0.35;0.05;0.35" dur="1.4s" repeatCount="indefinite"/></circle>')

        if shape == "rect":
            parts.append(f'<rect x="{px-radius}" y="{py-radius}" width="{radius*2}" height="{radius*2}" rx="5" fill="{color}" stroke="#0d0e13" stroke-width="2"/>')
        else:
            parts.append(f'<circle cx="{px}" cy="{py}" r="{radius}" fill="{color}" stroke="#0d0e13" stroke-width="2"/>')

        parts.append(f'<text x="{px}" y="{py+radius+13}" fill="#c8cbd8" font-size="10.5" text-anchor="middle" font-family="monospace">{label}</text>')
        parts.append(f'<text x="{px}" y="{py+4}" fill="#0d0e13" font-size="10" font-weight="bold" text-anchor="middle" font-family="monospace">{int(score)}</text>')
        if pred - score > 8:
            parts.append(f'<text x="{px}" y="{py-radius-6}" fill="#ff9d5c" font-size="9" text-anchor="middle" font-family="monospace">↑{int(pred)}</text>')

    parts.append("</svg>")
    return "".join(parts)


# ──────────────────────────────────────────────────────────────────────────
# HEADER
# ──────────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
.block-container {padding-top: 1.4rem;}
div[data-testid="stMetricValue"] {font-size: 1.4rem;}
.sp-banner {padding: 10px 16px; border-radius: 10px; font-family: monospace; font-size: 0.95rem; margin-bottom: 8px;}
.sp-danger {background: rgba(255,77,77,0.14); border: 1px solid #ff4d4d; color: #ffb3b3;}
.sp-ok {background: rgba(55,194,111,0.12); border: 1px solid #37c26f; color: #b7f0cd;}
.cam-caption {font-family: monospace; font-size: 0.78rem; color: #9aa0b4; margin-top: -8px;}
</style>
""", unsafe_allow_html=True)

st.title("🏟️ StadiumPulse")
st.caption("Multi-camera crowd-surge & bottleneck prediction — live simulated demo (synthetic feeds, no external video/API required)")

top_l, top_r = st.columns([3, 1])
with top_r:
    st.session_state.running = st.toggle("▶ Live simulation running", value=st.session_state.get("running", True))
    refresh_ms = st.select_slider("Refresh rate", options=[200, 350, 500, 800], value=350, label_visibility="collapsed")
    st.caption(f"Updating every {refresh_ms} ms")

# ──────────────────────────────────────────────────────────────────────────
# ADVANCE ONE STEP
# ──────────────────────────────────────────────────────────────────────────
if st.session_state.running:
    advance_simulation()

forecast = st.session_state.get("forecast", {z: 20.0 for z in ZONE_IDS})
surge_zone = st.session_state.surge_zone

# ──────────────────────────────────────────────────────────────────────────
# FORECAST BANNER
# ──────────────────────────────────────────────────────────────────────────
if surge_zone:
    minutes = random.randint(*FORECAST_HORIZON_MIN)
    st.markdown(
        f'<div class="sp-banner sp-danger">⚠️ <b>SURGE FORECAST</b> — '
        f'{ZONE_LABEL[surge_zone]} projected to breach danger threshold '
        f'({forecast[surge_zone]:.0f}/100) within ~{minutes} min. '
        f'Recommended actions below.</div>',
        unsafe_allow_html=True,
    )
else:
    st.markdown(
        '<div class="sp-banner sp-ok">✅ All zones nominal — no forecast breaches in the 3–10 min horizon.</div>',
        unsafe_allow_html=True,
    )

# ──────────────────────────────────────────────────────────────────────────
# CAMERA GRID (LIVE VIDEO)
# ──────────────────────────────────────────────────────────────────────────
st.subheader("📹 Live Camera Grid — Detection + Density Overlay")
cam_cols = st.columns(len(CAMERA_ZONES))
for col, z in zip(cam_cols, CAMERA_ZONES):
    cam = st.session_state.cams[z]
    score = st.session_state.density_now[z]
    state = zone_state(score)
    frame = cam.render_frame(score, state)
    with col:
        st.image(frame, use_container_width=True)
        st.markdown(
            f'<div class="cam-caption">state: <b style="color:{density_color(score)}">{state.upper()}</b> '
            f'&nbsp;|&nbsp; forecast(6m): {forecast.get(z, score):.0f}/100</div>',
            unsafe_allow_html=True,
        )

st.divider()

# ──────────────────────────────────────────────────────────────────────────
# VENUE MAP + FORECAST TREND + ACTIONS
# ──────────────────────────────────────────────────────────────────────────
map_col, right_col = st.columns([1.15, 1])

with map_col:
    st.subheader("🗺️ Venue Heat Map — Zone Graph")
    svg = render_venue_svg(st.session_state.density_now, forecast, surge_zone)
    st.markdown(svg, unsafe_allow_html=True)
    st.caption("Node size/shape = zone type (■ gate, ● stairwell/concourse) · color = live density · "
               "edge thickness = learned flow weight · pulsing ring = forecast breach")

with right_col:
    st.subheader("📈 Forecast Trend")
    trend_zone = surge_zone or max(CAMERA_ZONES, key=lambda z: st.session_state.density_now[z])
    hist = list(st.session_state.history[trend_zone])[-60:]
    if len(hist) >= 2:
        chart_data = {"density": hist}
        st.line_chart(chart_data, height=180)
    st.caption(f"Tracking: **{ZONE_LABEL[trend_zone]}** · current {st.session_state.density_now[trend_zone]:.0f}/100 "
               f"· forecast(6m) {forecast.get(trend_zone, 0):.0f}/100")

    m1, m2, m3 = st.columns(3)
    m1.metric("Zones ≥ warn", sum(1 for v in st.session_state.density_now.values() if v >= WARN_THRESHOLD))
    m2.metric("Zones ≥ danger", sum(1 for v in st.session_state.density_now.values() if v >= DANGER_THRESHOLD))
    m3.metric("Sim tick", st.session_state.tick)

    st.subheader("🤖 Recommended Actions")
    if surge_zone:
        ranked = rank_actions(st.session_state.graph, st.session_state.density_now, surge_zone)
        for i, r in enumerate(ranked):
            tag = "🥇" if i == 0 else ("🥈" if i == 1 else "🥉")
            st.markdown(
                f"**{tag} {r['action']}** — projected risk reduction "
                f"**{r['risk_reduction']:.1f} pts** (→ {r['projected_density']:.0f}/100) "
                f"at {ZONE_LABEL[surge_zone]}"
            )
        st.caption("Ranked by an agent-based pedestrian-flow simulation over the live zone graph.")
    else:
        st.caption("No active surge forecast — action simulator idle.")

st.divider()
log_col1, log_col2 = st.columns([1, 1])
with log_col1:
    st.subheader("🧾 Event Log")
    if st.session_state.event_log:
        for e in st.session_state.event_log:
            st.markdown(f"- `{e}`")
    else:
        st.caption("No breach events yet.")
with log_col2:
    st.subheader("🕸️ Pipeline Status")
    st.markdown(
        "- ✅ 4 simulated camera feeds → detection + density pipeline\n"
        "- ✅ Zone graph online, edge weights updating continuously\n"
        "- ✅ ST-GNN forecaster: 3–10 min horizon\n"
        "- ✅ Agent-based flow simulator ready for action ranking\n"
        "- ✅ FastAPI/Kafka backend layer *(simulated in-process for this demo)*"
    )

# ──────────────────────────────────────────────────────────────────────────
# AUTO-REFRESH LOOP (keeps the video + graphs live)
# ──────────────────────────────────────────────────────────────────────────
if st.session_state.running:
    time.sleep(refresh_ms / 1000.0)
    st.rerun()