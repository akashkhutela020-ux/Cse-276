"""Vercel Serverless Function: Run a 1-hour simulation comparing Fixed vs AI."""

import json
import math
import os
import random
from http.server import BaseHTTPRequestHandler
from typing import Dict, List, Tuple

def _load_model_data() -> Dict:
    base_dir = os.path.dirname(os.path.abspath(__file__))
    candidates = [
        os.path.join(base_dir, "model_data.json"),
        os.path.join(base_dir, "..", "public", "model_data.json"),
    ]
    for path in candidates:
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                return json.load(f)
    raise FileNotFoundError(f"Could not find model_data.json in {candidates}")


MODEL_DATA = _load_model_data()

Q_TABLE = MODEL_DATA["q_table"]
DOUBLE_Q_TABLE = MODEL_DATA.get("double_q_table")
CFG = MODEL_DATA["config"]

WEATHER_MULTIPLIERS = {
    "clear": 1.0,
    "rain": 0.80,
    "snow": 0.65,
}
EMERGENCY_STEPS = {180, 360, 540}  # 15m, 30m, 45m into the 1-hour run


def _poisson(lam: float, rng: random.Random) -> int:
    """Knuth Poisson sampler using Python stdlib only."""
    if lam <= 0.0:
        return 0
    if lam > 30.0:
        return max(0, int(round(rng.gauss(lam, math.sqrt(lam)))))
    L = math.exp(-lam)
    k = 0
    p = 1.0
    while p > L:
        k += 1
        p *= rng.random()
    return k - 1


def _bin_queue(q: int) -> int:
    if q <= 3:
        return 0
    if q <= 10:
        return 1
    if q <= 25:
        return 2
    return 3


def _bin_hour(hour: int) -> int:
    if 6 <= hour <= 9:
        return 1
    if 10 <= hour <= 15:
        return 2
    if 16 <= hour <= 21:
        return 3
    return 0


def _bin_duration(elapsed_sec: int) -> int:
    if elapsed_sec < 20:
        return 0
    if elapsed_sec < 40:
        return 1
    return 2


def run_one_hour(
    ew_hourly_raw: float,
    ns_hourly_raw: float,
    hour: int,
    mode: str,
    seed: int,
    weather: str = "clear",
    emergency: bool = False,
) -> Dict:
    rng = random.Random(seed)
    step_s = CFG["step_seconds"]
    yellow_s = CFG["yellow_lost_seconds"]
    weather_mult = WEATHER_MULTIPLIERS.get(weather, 1.0)
    sat_rate = CFG["saturation_rate"] * weather_mult
    scale = CFG["demand_scale_factor"]
    min_green = CFG["min_green_seconds"]
    max_green = CFG["max_green_seconds"]
    fixed_green = CFG["fixed_green_seconds"]

    ew_rate = (ew_hourly_raw * scale) / 3600.0
    ns_rate = (ns_hourly_raw * scale) / 3600.0
    steps = 3600 // step_s

    q_ew, q_ns = 0, 0
    phase = 0  # 0 = EW green, 1 = NS green
    phase_elapsed = 0
    carry = 0.0

    total_wait_sec = 0.0
    total_q_sum = 0
    max_q = 0
    departed_total = 0
    switches = 0
    timeline: List[Dict] = []

    h_bin = _bin_hour(hour)
    dq_table = MODEL_DATA.get("double_q_table") or Q_TABLE

    for s in range(steps):
        em_active = emergency and any(0 <= (s - es) < 4 for es in EMERGENCY_STEPS)
        em_corridor = 1 if (s // 180) % 2 == 1 else 0  # Alternate NS / EW emergency approach

        if mode == "fixed":
            action = 1 if phase_elapsed >= fixed_green else 0
        elif em_active and phase != em_corridor:
            # Adaptive controllers preempt immediately for emergency vehicles
            action = 1
        elif em_active and phase == em_corridor:
            action = 0
        elif phase_elapsed < min_green:
            action = 0
        elif phase_elapsed >= max_green:
            action = 1
        elif mode == "max_pressure":
            if phase == 0:
                action = 1 if ((q_ew == 0 and q_ns > 0) or (q_ns > q_ew + 2)) else 0
            else:
                action = 1 if ((q_ns == 0 and q_ew > 0) or (q_ew > q_ns + 2)) else 0
        elif mode == "double_q" and MODEL_DATA.get("double_q_table"):
            d_bin = _bin_duration(phase_elapsed)
            q_vals = dq_table[_bin_queue(q_ew)][_bin_queue(q_ns)][phase][d_bin][h_bin]
            action = 0 if q_vals[0] >= q_vals[1] else 1
        else:
            q_vals = Q_TABLE[_bin_queue(q_ew)][_bin_queue(q_ns)][phase][h_bin]
            action = 0 if q_vals[0] >= q_vals[1] else 1

        if action == 1:
            switches += 1
            phase = 1 - phase
            phase_elapsed = step_s
            carry = 0.0
            eff_green = float(step_s - yellow_s)
        else:
            phase_elapsed += step_s
            eff_green = float(step_s)

        q_ew += _poisson(ew_rate * step_s, rng)
        q_ns += _poisson(ns_rate * step_s, rng)

        cap = eff_green * sat_rate + carry
        max_dep = int(cap)
        if phase == 0:
            dep = min(q_ew, max_dep)
            q_ew -= dep
            carry = (cap - dep) if q_ew > 0 else 0.0
        else:
            dep = min(q_ns, max_dep)
            q_ns -= dep
            carry = (cap - dep) if q_ns > 0 else 0.0

        q_tot = q_ew + q_ns
        total_q_sum += q_tot
        total_wait_sec += q_tot * step_s
        departed_total += dep
        if q_tot > max_q:
            max_q = q_tot

        # Sample every 6th step (30s intervals) for smooth frontend playback
        if s % 6 == 0:
            timeline.append(
                {
                    "sec": (s + 1) * step_s,
                    "q_ew": q_ew,
                    "q_ns": q_ns,
                    "phase": phase,
                    "phase_elapsed": phase_elapsed,
                    "switched": action == 1,
                    "emergency": em_corridor if em_active else -1,
                }
            )

    return {
        "avg_wait_sec": round(total_wait_sec / max(departed_total, 1), 2),
        "avg_queue": round(total_q_sum / steps, 2),
        "max_queue": max_q,
        "throughput": departed_total,
        "switches": switches,
        "co2_kg": round(total_wait_sec * 0.00065, 2),
        "timeline": timeline,
    }


class handler(BaseHTTPRequestHandler):
    def _send_json(self, status_code: int, payload: Dict) -> None:
        resp = json.dumps(payload).encode("utf-8")
        self.send_response(status_code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(resp)))
        self.end_headers()
        self.wfile.write(resp)

    def do_GET(self) -> None:
        handler._send_json(
            self,
            200,
            {
                "status": "ok",
                "q_table_loaded": bool(Q_TABLE),
                "double_q_loaded": bool(MODEL_DATA.get("double_q_table")),
                "config": CFG,
            },
        )

    def do_POST(self) -> None:
        try:
            length = int(self.headers.get("Content-Length", 0))
            body = self.rfile.read(length) if length > 0 else b"{}"
            params = json.loads(body.decode("utf-8")) if body else {}

            ew_vol = float(params.get("ew_volume", 4500))
            ns_vol = float(params.get("ns_volume", ew_vol * 0.40))
            hour = int(params.get("hour", 8)) % 24
            seed = int(params.get("seed", 42))
            weather = str(params.get("weather", "clear")).lower()
            emergency = bool(params.get("emergency", False))
            model_key = str(params.get("model", "double_q")).lower()

            fixed_res = run_one_hour(ew_vol, ns_vol, hour, "fixed", seed, weather, emergency)
            mp_res = run_one_hour(ew_vol, ns_vol, hour, "max_pressure", seed, weather, emergency)
            ql_res = run_one_hour(ew_vol, ns_vol, hour, "ai", seed, weather, emergency)
            dq_res = run_one_hour(ew_vol, ns_vol, hour, "double_q", seed, weather, emergency)

            selected = {
                "max_pressure": mp_res,
                "q_learning": ql_res,
                "ai": ql_res,
                "double_q": dq_res,
            }.get(model_key, dq_res)

            handler._send_json(
                self,
                200,
                {
                    "fixed": fixed_res,
                    "max_pressure": mp_res,
                    "q_learning": ql_res,
                    "double_q": dq_res,
                    "ai": selected,
                },
            )
        except Exception as exc:
            handler._send_json(self, 500, {"error": str(exc)})
