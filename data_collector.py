"""AI-ready dataset builder (3D forensic features).

This module scans the `results/` folder, reads each run's:
  - meta.json (inputs/context)
  - result_summary.json (if available)
  - OpenSees recorder outputs (fallback)

and exports a single CSV that can be used to train multi-output models:
  - Initiator (Hogging vs Sagging)
  - Redistribution_Index
  - Ductility (ratio + delta)
  - Failure_Mode

No third-party dependencies are required.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any


def _get(d: dict, path: str, default: Any = None) -> Any:
    """Safe nested-get using dot-separated path."""
    cur: Any = d
    for key in path.split("."):
        if not isinstance(cur, dict) or key not in cur:
            return default
        cur = cur[key]
    return cur


def _load_json(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None


def _flatten_timeline(tl: dict | None) -> dict:
    if not isinstance(tl, dict):
        return {}
    out = {}
    for k, v in tl.items():
        if isinstance(v, (str, int, float)) or v is None:
            out[f"timeline.{k}"] = v
    return out



def _capacity_envelope(disp: list[float], load: list[float], tol: float = 1e-9) -> tuple[list[float], list[float]]:
    """Build a displacement-sorted capacity envelope suitable for snap-back data.

    Research-standard approach:
    1) Sort by displacement magnitude.
    2) Collapse duplicate displacements by taking the maximum load at the same displacement.
    3) Apply cumulative maximum to obtain the upper (capacity) envelope.

    Returns:
        (d_env, p_env) where d_env is strictly increasing and p_env is non-decreasing.
    """
    if not disp or not load:
        return [], []
    pairs = []
    for d, p in zip(disp, load):
        try:
            fd = float(d)
            fp = float(p)
        except Exception:
            continue
        if not math.isfinite(fd) or not math.isfinite(fp):
            continue
        pairs.append((abs(fd), abs(fp)))

    if not pairs:
        return [], []

    pairs.sort(key=lambda x: x[0])

    # Collapse duplicates in displacement
    d_u: list[float] = []
    p_u: list[float] = []
    for d, p in pairs:
        if not d_u or abs(d - d_u[-1]) > tol:
            d_u.append(d)
            p_u.append(p)
        else:
            # same displacement -> keep max load
            if p > p_u[-1]:
                p_u[-1] = p

    # Cumulative maximum to get capacity envelope
    p_env: list[float] = []
    cur = -1.0e30
    for p in p_u:
        if p > cur:
            cur = p
        p_env.append(cur)

    return d_u, p_env


def _first_crossing_x_for_y(d: list[float], y: list[float], y_target: float) -> float | None:
    """Given non-decreasing y vs increasing d, find d at which y crosses y_target (linear interp)."""
    if not d or not y:
        return None
    if y_target <= y[0]:
        return d[0]
    for i in range(1, len(y)):
        if y[i] >= y_target:
            y0, y1 = y[i - 1], y[i]
            x0, x1 = d[i - 1], d[i]
            if abs(y1 - y0) < 1e-12:
                return x1
            t = (y_target - y0) / (y1 - y0)
            return x0 + t * (x1 - x0)
    return None


def build_ai_dataset(results_root: str | Path = "results", out_csv: str | Path = "comprehensive_ai_db.csv") -> Path:
    """Build a single CSV dataset from all `run_*` folders under `results_root`."""
    from opensees.post_3d import summarize_3d_advanced  # local import to keep module light

    results_root = Path(results_root)
    out_csv = Path(out_csv)

    rows: list[dict[str, Any]] = []

    for run_dir in sorted(results_root.glob("run_*")):
        if not run_dir.is_dir():
            continue

        meta = _load_json(run_dir / "meta.json") or {}
        params = meta.get("params", {}) if isinstance(meta, dict) else {}

        # Prefer summary written by runner_3d (fast, stable)
        summary = _load_json(run_dir / "result_summary.json")
        if not summary:
            # Fallback: compute directly from recorder outputs
            try:
                summary = summarize_3d_advanced(run_dir)
            except Exception:
                summary = {}

        timeline = summary.get("timeline_data") if isinstance(summary, dict) else None

        entry: dict[str, Any] = {
            "run_dir": run_dir.name,

            # ------------------------
            # Context / constraints (X)
            # ------------------------
            "span_len_mm": float(_get(params, "beam.span_L", 0.0) or 0.0),
            "beam_width_mm": float(_get(params, "beam.b", 0.0) or 0.0),
            "beam_depth_mm": float(_get(params, "beam.h", 0.0) or 0.0),
            "fc_MPa": float(_get(params, "materials.fc", 0.0) or 0.0),
            "Ec_MPa": float(_get(params, "materials.Ec", 0.0) or 0.0),
            "fy_rebar_MPa": float(_get(params, "materials.fy", 0.0) or 0.0),
            "Es_rebar_MPa": float(_get(params, "materials.Es", 0.0) or 0.0),

            # ------------------------
            # Design variables (X)
            # ------------------------
            "plate_t_top_mm": float(_get(params, "plate.t_top", 0.0) or 0.0),
            "plate_t_side_mm": float(_get(params, "plate.t_side", 0.0) or 0.0),
            "plate_Lp_mm": float(_get(params, "plate.Lp", 0.0) or 0.0),
            "plate_Le_mm": float(_get(params, "plate.Le", 0.0) or 0.0),
            "web_bolt_dia_mm": float(_get(params, "connection.web_bolts.diameter", 0.0) or 0.0),
            "top_anchor_dia_mm": float(_get(params, "connection.top_anchors.diameter", 0.0) or 0.0),
        }

        # ------------------------
        # Outputs / targets (Y)
        # ------------------------
        if isinstance(summary, dict):
            entry.update({
                "status": summary.get("status"),
                "completion_ratio": summary.get("completion_ratio"),
                "peak_P_kN": summary.get("peak_P_kN"),
                "peak_delta_mm": summary.get("peak_delta_mm"),
                "failure_mode": summary.get("failure_mode"),

                # Legacy metrics (kept for backward compatibility)
                "max_bolt_slip_mm": summary.get("max_bolt_slip_mm") or summary.get("Bolt_Max_Slip_mm"),
                "max_plate_strain": summary.get("max_plate_strain"),
                "max_rebar_strain": summary.get("max_rebar_strain") or summary.get("Rebar_Max_Strain"),
                "min_conc_strain": summary.get("min_conc_strain") or summary.get("Conc_Min_Strain"),

                # New forensic metrics (mesh-invariant sensors)
                "Rebar_Max_Stress_MPa": summary.get("Rebar_Max_Stress_MPa"),
                "Rebar_Max_Strain": summary.get("Rebar_Max_Strain"),
                "Bolt_Max_Shear_kN": summary.get("Bolt_Max_Shear_kN"),
                "Bolt_Max_Slip_mm": summary.get("Bolt_Max_Slip_mm"),
                "Bolt_Max_Tension_kN": summary.get("Bolt_Max_Tension_kN"),
                "Conc_Min_Strain": summary.get("Conc_Min_Strain"),
                "Conc_Max_Comp_Disp_mm": summary.get("Conc_Max_Comp_Disp_mm"),

                "moment_redistribution": summary.get("moment_redistribution"),
            })

        # ------------------------
        # Derived research KPIs (Y)
        # ------------------------
        # 1) Moment redistribution β
        # runner_3d writes: summary["moment_redistribution"]["beta_avg_pct"] (and/or left/right) as arrays.
        # We store:
        #   - moment_redistribution_beta_max_pct: signed maximum (finite only)
        #   - moment_redistribution_beta_max_abs_pct: absolute maximum (often used as a 'capacity' indicator)
        #   - moment_redistribution_beta: ratio = max_abs_pct / 100
        beta_max_pct = None
        beta_max_abs_pct = None
        beta_ratio = None

        mr = summary.get("moment_redistribution") if isinstance(summary, dict) else None
        if isinstance(mr, dict):
            series = mr.get("beta_avg_pct")
            if series is None:
                series = mr.get("beta_left_pct") or mr.get("beta_right_pct")

            vals = []
            if isinstance(series, list):
                for x in series:
                    try:
                        if x is None:
                            continue
                        fx = float(x)
                        if not math.isfinite(fx):
                            continue
                        vals.append(fx)
                    except Exception:
                        continue
            elif isinstance(series, (int, float)):
                fx = float(series)
                if math.isfinite(fx):
                    vals = [fx]

            if vals:
                beta_max_pct = max(vals)
                beta_max_abs_pct = max(abs(v) for v in vals)
                beta_ratio = float(beta_max_abs_pct) / 100.0

        entry["moment_redistribution_beta_max_pct"] = beta_max_pct
        entry["moment_redistribution_beta_max_abs_pct"] = beta_max_abs_pct
        entry["moment_redistribution_beta"] = beta_ratio
        entry["moment_redistribution_beta_pct"] = beta_max_abs_pct
        # 2) Ductility index
        # Prefer forensic timeline (written by runner_3d), otherwise compute a robust proxy from P-Δ.
        tl = timeline if isinstance(timeline, dict) else {}
        entry["ductility_index"] = tl.get("Ductility_Ratio") if isinstance(tl, dict) else None

        if entry["ductility_index"] is None:
            try:
                # Local import: avoid cost when not needed
                from opensees.post_3d import read_p_delta_3d
                d_mm, P_kN, _ = read_p_delta_3d(run_dir)

                # Capacity envelope (handles snap-back)
                d_env, p_env = _capacity_envelope(d_mm, P_kN)

                if d_env and p_env:
                    Pmax = max(p_env)
                    d_75 = _first_crossing_x_for_y(d_env, p_env, 0.75 * Pmax)
                    if d_75 is not None and d_75 > 1e-9:
                        d_y = d_75 / 0.75
                        d_u = max(d_env)
                        entry["ductility_index"] = (d_u / d_y) if d_y > 1e-9 else None
            except Exception:
                pass
        # 3) Failure trigger (initiating limit state)
        entry["failure_trigger"] = (
            tl.get("Failure_Mode") if isinstance(tl, dict) else None
        ) or (summary.get("failure_mode") if isinstance(summary, dict) else None)

        entry.update(_flatten_timeline(timeline))

        rows.append(entry)

    # Write CSV
    fieldnames: list[str] = []
    for r in rows:
        for k in r.keys():
            if k not in fieldnames:
                fieldnames.append(k)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=fieldnames)
        wr.writeheader()
        for r in rows:
            wr.writerow(r)

    return out_csv


def main() -> int:
    p = argparse.ArgumentParser(description="Build an AI-ready dataset from OpenSees 3D runs")
    p.add_argument("--results", default="results", help="Path to results folder (default: results)")
    p.add_argument("--out", default="comprehensive_ai_db.csv", help="Output CSV path")
    args = p.parse_args()

    out = build_ai_dataset(args.results, args.out)
    print(f"[OK] Wrote dataset: {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
