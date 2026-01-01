# -*- coding: utf-8 -*-
"""
Post-processing utilities for 3D OpenSees analysis.

3D Model characteristics:
- ndm = 3, ndf = 6 (Ux, Uy, Uz, Rx, Ry, Rz)
- Section deformation: [eps, kappa_y, kappa_z, gamma_yz, gamma_xz, gamma_xy]
- Section force: [N, My, Mz, Vyz, Vxz, T]
- Node reactions: [Rx, Ry, Rz, Mx, My, Mz]

Files expected in run_dir/results:
- curve_disp.out : columns (lam, dispY_mm)
- curve_load.out : columns (lam, R_Ly_N, R_My_N, R_Ry_N)
- mphi_*_def.out : columns (time, eps, kappa_y, kappa_z, gamma_yz, gamma_xz, gamma_xy)
- mphi_*_force.out : columns (time, N, My, Mz, Vyz, Vxz, T)
"""

from __future__ import annotations

from pathlib import Path
from typing import List, Tuple, Dict


def _read_cols(path: Path) -> List[List[float]]:
    """Read whitespace-separated numeric columns, skipping non-numeric lines."""
    rows: List[List[float]] = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        s = line.strip()
        if not s or s.startswith("#"):
            continue
        parts = s.split()
        try:
            rows.append([float(x) for x in parts])
        except Exception:
            continue
    return rows



def read_bolt_firstrow_slip_3d(run_dir: str | Path) -> dict:
    """Reads first-row bolt zeroLength deformations (shear slip) from results/bolt_firstrow_def.out."""
    run_dir = Path(run_dir)
    fpath = run_dir / 'results' / 'bolt_firstrow_def.out'
    rows = _read_cols(fpath)
    t = []
    slip_mm = []
    tension_mm = []
    max_slip = 0.0
    max_tension = 0.0
    n_elems = 0
    if rows:
        # Columns: time, (dx, dy, dz) per element, repeated.
        # We treat shear slip magnitude as sqrt(dx^2 + dz^2).
        ncols = max(len(r) for r in rows)
        if ncols >= 4:
            n_elems = (ncols - 1) // 3
        for i, r in enumerate(rows):
            # time / load factor
            try:
                t_i = float(r[0]) if r else float(i)
            except Exception:
                t_i = float(i)

            step_max_slip = 0.0
            step_max_tension = 0.0
            for k in range(1, len(r), 3):
                if k + 2 >= len(r):
                    continue
                dx, dy, dz = float(r[k]), float(r[k + 1]), float(r[k + 2])
                slip = (dx * dx + dz * dz) ** 0.5
                if slip > step_max_slip:
                    step_max_slip = slip
                if abs(dy) > step_max_tension:
                    step_max_tension = abs(dy)

            t.append(t_i)
            slip_mm.append(step_max_slip)
            tension_mm.append(step_max_tension)

            if step_max_slip > max_slip:
                max_slip = step_max_slip
            if step_max_tension > max_tension:
                max_tension = step_max_tension

    return {
        "time": t,
        "slip_mm": slip_mm,
        "tension_mm": tension_mm,
        "max_slip_mm": max_slip,
        "max_tension_mm": max_tension,
        "n_elems": n_elems,
    }


def read_bolt_slip_3d(run_dir: str | Path) -> list[float]:
    """Return a per-step maximum bolt slip series (mm).

    For 3D runs we record the first-row web-bolt deformations in
    `results/bolt_firstrow_def.out`. This helper reduces those triplets
    into a single "max slip per step" list.
    """
    diag = read_bolt_firstrow_slip_3d(run_dir)
    if isinstance(diag, dict):
        s = diag.get("slip_mm")
        if isinstance(s, list):
            return [float(v) for v in s]
    return []

# (stress/strain point-gauge readers removed; use global curves + bolt slip)


def read_p_delta_3d(run_dir: str | Path, which: str = "L", pref_total_N: float | None = None) -> Tuple[List[float], List[float], Dict]:
    """Return displacement (mm) and total load (kN) for plotting P-δ.

    3D specific: reads vertical displacement (DOF 2 = Y) and vertical reactions.
    """
    run_dir = Path(run_dir)
    results_dir = run_dir / "results"

    disp_file = results_dir / "curve_disp.out"
    if not disp_file.exists():
        disp_file = results_dir / f"disp_{which}.out"

    reac_file = results_dir / "curve_load.out"
    if not reac_file.exists():
        reac_file = results_dir / "reactions.out"

    disp = _read_cols(disp_file)
    reac = _read_cols(reac_file)

    # Align by row index (step order)
    n = len(disp)
    if reac:
        n = min(n, len(reac))

    delta_mm: List[float] = []
    P_kN: List[float] = []
    P_from_lambda_kN: List[float] = []
    P_from_reac_kN: List[float] = []

    can_use_lambda = pref_total_N is not None and float(pref_total_N) > 0.0
    use_reactions = bool(reac)
    used = "reactions" if use_reactions else ("lambda" if can_use_lambda else "none")

    for i in range(n):
        drow = disp[i]
        if len(drow) < 2:
            continue

        lam = float(drow[0])
        uy = float(drow[1])
        delta_mm.append(abs(uy))  # positive magnitude

        if use_reactions:
            rrow = reac[i]
            if len(rrow) >= 4:
                # 3D: reactions are vertical (Y direction)
                RL, RM, RR = float(rrow[1]), float(rrow[2]), float(rrow[3])
                P_N = RL + RM + RR
            elif len(rrow) >= 2:
                P_N = float(rrow[1])
            else:
                P_N = 0.0
            P_from_reac_kN.append(abs(P_N) / 1000.0)
            P_kN.append(P_from_reac_kN[-1])
        else:
            if can_use_lambda:
                P_from_lambda_kN.append(abs(lam) * float(pref_total_N) / 1000.0)
                P_kN.append(P_from_lambda_kN[-1])
            else:
                P_kN.append(0.0)

    diag: Dict = {
        "disp_file": str(disp_file),
        "reac_file": str(reac_file),
        "n_steps": len(P_kN),
        "used": used,
        "mode": "3D",
    }

    # Additional diagnostics (signed reactions + optional guided-loading drift)
    try:
        if reac:
            RL_s = [float(r[1]) for r in reac if len(r) >= 4]
            RR_s = [float(r[3]) for r in reac if len(r) >= 4]
            diag["has_uplift"] = any((rl < 0.0) or (rr < 0.0) for rl, rr in zip(RL_s, RR_s))
            if RL_s:
                diag["R_L_min_kN"] = min(RL_s) / 1000.0
                diag["R_L_last_kN"] = RL_s[-1] / 1000.0
            if RR_s:
                diag["R_R_min_kN"] = min(RR_s) / 1000.0
                diag["R_R_last_kN"] = RR_s[-1] / 1000.0
            # If the Tcl curve_load file has extra columns (uLoadLx, uLoadRx, uLoadLz, uLoadRz), store max abs values
            if len(reac[0]) >= 8:
                uLx = [float(r[4]) for r in reac]
                uRx = [float(r[5]) for r in reac]
                uLz = [float(r[6]) for r in reac]
                uRz = [float(r[7]) for r in reac]
                diag["uLoadLx_maxAbs_mm"] = max(abs(v) for v in uLx) if uLx else 0.0
                diag["uLoadRx_maxAbs_mm"] = max(abs(v) for v in uRx) if uRx else 0.0
                diag["uLoadLz_maxAbs_mm"] = max(abs(v) for v in uLz) if uLz else 0.0
                diag["uLoadRz_maxAbs_mm"] = max(abs(v) for v in uRz) if uRz else 0.0
    except Exception:
        pass
    if use_reactions and can_use_lambda and disp and reac:
        lam_last = float(disp[n-1][0])
        diag["P_last_lambda_kN"] = abs(lam_last) * float(pref_total_N) / 1000.0
        diag["P_last_reac_kN"] = P_from_reac_kN[-1] if P_from_reac_kN else None
        if diag["P_last_reac_kN"] is not None:
            denom = max(1e-9, abs(diag["P_last_lambda_kN"]))
            diag["P_mismatch_rel"] = abs(diag["P_last_reac_kN"] - diag["P_last_lambda_kN"]) / denom

    return delta_mm, P_kN, diag


def read_reactions_3d(run_dir: str | Path, times: List[float]) -> Tuple[List[float], List[float], List[float]]:
    """Read support reactions from curve_load.out.

    Returns reaction magnitudes (kN) for plotting/diagnostics. This avoids sign-convention
    confusion in the GUI and makes capacity comparisons easier.

    If you need signed values, use diag information returned by read_p_delta_3d().
    """
    reac_file = Path(run_dir) / "results" / "curve_load.out"
    reac = _read_cols(reac_file)
    n = min(len(times), len(reac)) if reac else 0
    RL_kN, RM_kN, RR_kN = [], [], []
    for i in range(n):
        r = reac[i]
        if len(r) >= 4:
            RL_kN.append(abs(float(r[1])) / 1000.0)
            RM_kN.append(abs(float(r[2])) / 1000.0)
            RR_kN.append(abs(float(r[3])) / 1000.0)
    return RL_kN, RM_kN, RR_kN



def _mphi_from_files_3d(def_path: Path, force_path: Path) -> dict:
    """Read a 3D moment-curvature curve from OpenSees recorder files.

    The exact column order of `section deformation` / `section force` can vary with element
    formulation and OpenSees builds. We therefore:
      1) parse deformation into (kappaY, kappaZ) using common conventions,
      2) parse force into (My, Mz) using common conventions,
      3) pick the dominant bending axis automatically (largest max |M|).

    Units:
      - curvature is returned in 1/mm
      - moment is returned in kN-m (assuming model uses N and mm, so moment is N-mm)
    """
    drows = _read_cols(def_path)
    frows = _read_cols(force_path)
    if not drows or not frows:
        return {"phi_1_per_mm": [], "M_kNm": [], "axis": None}

    n = min(len(drows), len(frows))

    t = []
    kY, kZ = [], []
    My, Mz = [], []

    for i in range(n):
        d = drows[i]
        f = frows[i]
        if len(d) < 2 or len(f) < 2:
            continue

        # time / load factor (column 0)
        try:
            t.append(float(d[0]))
        except Exception:
            t.append(float(i))

        dvec = d[1:]  # exclude time
        fvec = f[1:]  # exclude time

        # --- Deformation vector (common for 3D fiber+torsion):
        # [eps_axial, kappaY, kappaZ] or [eps_axial, kappaY, kappaZ, gammaT]
        if len(dvec) >= 3:
            ky = float(dvec[1])
            kz = float(dvec[2])
        else:
            # fallback: take last two as curvatures (best effort)
            ky = float(dvec[-2]) if len(dvec) >= 2 else 0.0
            kz = float(dvec[-1]) if len(dvec) >= 1 else 0.0

        # --- Force vector:
        # Often for 3D beam sections: [P, Vy, Vz, T, My, Mz] (moments are last two)
        # Sometimes: [P, My, Mz, T] or [P, My, Mz]
        if len(fvec) >= 6:
            my = float(fvec[-2])
            mz = float(fvec[-1])
        elif len(fvec) >= 3:
            my = float(fvec[1])
            mz = float(fvec[2])
        else:
            my = 0.0
            mz = 0.0

        kY.append(ky)
        kZ.append(kz)
        # Convert N-mm -> kN-m
        My.append(my / 1.0e6)
        Mz.append(mz / 1.0e6)

    if not My and not Mz:
        return {"t": [], "phi_1_per_mm": [], "M_kNm": [], "axis": None}

    maxMy = max(abs(m) for m in My) if My else 0.0
    maxMz = max(abs(m) for m in Mz) if Mz else 0.0

    if maxMz >= maxMy:
        return {"t": t, "phi_1_per_mm": kZ, "M_kNm": Mz, "axis": "Z", "My_kNm": My, "Mz_kNm": Mz, "kY": kY, "kZ": kZ}
    else:
        return {"t": t, "phi_1_per_mm": kY, "M_kNm": My, "axis": "Y", "My_kNm": My, "Mz_kNm": Mz, "kY": kY, "kZ": kZ}



def read_mphi_3d(run_dir: str | Path, make_positive: bool = True) -> dict:
    """Read hogging and sagging M-phi curves for the 3D model.

    If make_positive=True, both hogging and sagging are returned in the positive quadrant
    (absolute values) to simplify comparison in the GUI.

    The chosen bending axis is detected automatically for each curve.
    """
    run_dir = Path(run_dir)
    rdir = run_dir / "results"

    curves = {}
    for key in ["hog_L", "hog_R", "sag_L", "sag_R"]:
        curves[key] = _mphi_from_files_3d(
            rdir / f"mphi_{key}_def.out",
            rdir / f"mphi_{key}_force.out",
        )

    def _pick_best(a: dict, b: dict) -> dict:
        # Prefer the curve with more points; tie-break by larger max |M|
        la = len(a.get("M_kNm", []) or [])
        lb = len(b.get("M_kNm", []) or [])
        if la != lb:
            return a if la > lb else b
        ma = max((abs(x) for x in (a.get("M_kNm") or [])), default=0.0)
        mb = max((abs(x) for x in (b.get("M_kNm") or [])), default=0.0)
        return a if ma >= mb else b

    hog = _pick_best(curves["hog_L"], curves["hog_R"])
    sag = _pick_best(curves["sag_L"], curves["sag_R"])

    def _posify(curve: dict) -> dict:
        phi = curve.get("phi_1_per_mm", []) or []
        M = curve.get("M_kNm", []) or []
        axis = curve.get("axis", None)
        if make_positive:
            phi = [abs(v) for v in phi]
            M = [abs(v) for v in M]
        return {"phi_1_per_mm": phi, "M_kNm": M, "axis": axis}

    return {"hogging": _posify(hog), "sagging": _posify(sag), "mode": "3D", "positive": bool(make_positive)}


def read_mphi_3d_series(run_dir: str | Path, make_positive: bool = True) -> dict:
    """Read step-synchronized M-phi series for 3D runs.

    This is similar to :func:`read_mphi_3d` but keeps the *step/time* column
    (load factor) so that other scripts can align M-phi with P-Δ and strain gauges.

    Returns:
        {
          "hogging": {"t": [...], "phi_1_per_mm": [...], "M_kNm": [...], "axis": "Y"|"Z"|None},
          "sagging": {"t": [...], "phi_1_per_mm": [...], "M_kNm": [...], "axis": "Y"|"Z"|None},
          "mode": "3D",
          "positive": True/False
        }
    """
    run_dir = Path(run_dir)
    rdir = run_dir / "results"

    curves = {}
    for key in ["hog_L", "hog_R", "sag_L", "sag_R"]:
        curves[key] = _mphi_from_files_3d(
            rdir / f"mphi_{key}_def.out",
            rdir / f"mphi_{key}_force.out",
        )

    def _pick_best(a: dict, b: dict) -> dict:
        la = len(a.get("M_kNm", []) or [])
        lb = len(b.get("M_kNm", []) or [])
        if la != lb:
            return a if la > lb else b
        ma = max((abs(x) for x in (a.get("M_kNm") or [])), default=0.0)
        mb = max((abs(x) for x in (b.get("M_kNm") or [])), default=0.0)
        return a if ma >= mb else b

    hog = _pick_best(curves["hog_L"], curves["hog_R"])
    sag = _pick_best(curves["sag_L"], curves["sag_R"])

    def _posify(curve: dict) -> dict:
        t = curve.get("t", []) or []
        phi = curve.get("phi_1_per_mm", []) or []
        M = curve.get("M_kNm", []) or []
        axis = curve.get("axis", None)
        if make_positive:
            phi = [abs(v) for v in phi]
            M = [abs(v) for v in M]
        return {"t": t, "phi_1_per_mm": phi, "M_kNm": M, "axis": axis}

    return {"hogging": _posify(hog), "sagging": _posify(sag), "mode": "3D", "positive": bool(make_positive)}



def read_node_displacements_3d(run_dir: str | Path) -> dict:
    """Read all node displacements (3D: Ux, Uy, Uz)."""
    run_dir = Path(run_dir)
    disp_file = run_dir / "results" / "Node_displacements.out"
    
    if not disp_file.exists():
        return {"times": [], "nodes": {}, "mode": "3D"}
    
    rows = _read_cols(disp_file)
    if not rows:
        return {"times": [], "nodes": {}, "mode": "3D"}
    
    # First column is time, then 3 DOFs per node (Ux, Uy, Uz)
    times = [r[0] for r in rows]
    n_dofs = len(rows[0]) - 1
    n_nodes = n_dofs // 3
    
    nodes = {}
    for i in range(n_nodes):
        base = 1 + i * 3
        if base + 2 < len(rows[0]):
            nodes[i] = {
                "Ux": [r[base] for r in rows],
                "Uy": [r[base + 1] for r in rows],
                "Uz": [r[base + 2] for r in rows],
            }
    
    return {"times": times, "nodes": nodes, "mode": "3D"}


def read_node_rotations_3d(run_dir: str | Path) -> dict:
    """Read all node rotations (3D: Rx, Ry, Rz)."""
    run_dir = Path(run_dir)
    rot_file = run_dir / "results" / "Node_rotations.out"
    
    if not rot_file.exists():
        return {"times": [], "nodes": {}, "mode": "3D"}
    
    rows = _read_cols(rot_file)
    if not rows:
        return {"times": [], "nodes": {}, "mode": "3D"}
    
    times = [r[0] for r in rows]
    n_dofs = len(rows[0]) - 1
    n_nodes = n_dofs // 3
    
    nodes = {}
    for i in range(n_nodes):
        base = 1 + i * 3
        if base + 2 < len(rows[0]):
            nodes[i] = {
                "Rx": [r[base] for r in rows],
                "Ry": [r[base + 1] for r in rows],
                "Rz": [r[base + 2] for r in rows],
            }
    
    return {"times": times, "nodes": nodes, "mode": "3D"}


def read_force_reactions_3d(run_dir: str | Path) -> dict:
    """Read support force reactions (3D: Rx, Ry, Rz)."""
    run_dir = Path(run_dir)
    reac_file = run_dir / "results" / "Node_forceReactions.out"
    
    if not reac_file.exists():
        return {"times": [], "supports": {}, "mode": "3D"}
    
    rows = _read_cols(reac_file)
    if not rows:
        return {"times": [], "supports": {}, "mode": "3D"}
    
    times = [r[0] for r in rows]
    n_dofs = len(rows[0]) - 1
    n_supports = n_dofs // 3
    
    supports = {}
    support_names = ["Left", "Middle", "Right"]
    for i in range(min(n_supports, 3)):
        base = 1 + i * 3
        name = support_names[i] if i < len(support_names) else f"Support_{i}"
        if base + 2 < len(rows[0]):
            supports[name] = {
                "Rx_N": [r[base] for r in rows],
                "Ry_N": [r[base + 1] for r in rows],
                "Rz_N": [r[base + 2] for r in rows],
            }
    
    return {"times": times, "supports": supports, "mode": "3D"}


def read_moment_reactions_3d(run_dir: str | Path) -> dict:
    """Read support moment reactions (3D: Mx, My, Mz)."""
    run_dir = Path(run_dir)
    reac_file = run_dir / "results" / "Node_momentReactions.out"
    
    if not reac_file.exists():
        return {"times": [], "supports": {}, "mode": "3D"}
    
    rows = _read_cols(reac_file)
    if not rows:
        return {"times": [], "supports": {}, "mode": "3D"}
    
    times = [r[0] for r in rows]
    n_dofs = len(rows[0]) - 1
    n_supports = n_dofs // 3
    
    supports = {}
    support_names = ["Left", "Middle", "Right"]
    for i in range(min(n_supports, 3)):
        base = 1 + i * 3
        name = support_names[i] if i < len(support_names) else f"Support_{i}"
        if base + 2 < len(rows[0]):
            supports[name] = {
                "Mx_Nmm": [r[base] for r in rows],
                "My_Nmm": [r[base + 1] for r in rows],
                "Mz_Nmm": [r[base + 2] for r in rows],
            }
    
    return {"times": times, "supports": supports, "mode": "3D"}


def summarize_3d(run_dir: str | Path) -> dict:
    """Return a summary dict of analysis results (3D)."""
    run_dir = Path(run_dir)
    
    delta, P, diag = read_p_delta_3d(run_dir)
    
    peak_delta = max(delta) if delta else 0.0
    peak_P = max(P) if P else 0.0
    
    summary = {
        "run_dir": str(run_dir),
        "n_steps": len(delta),
        "delta_max_mm": peak_delta,
        "P_max_kN": peak_P,
        "peak_delta_mm": peak_delta,  # kept for GUI compatibility
        "peak_P_kN": peak_P,          # kept for GUI compatibility
        "mode": "3D",
    }
    
    # Reactions at max load
    if delta and P:
        idx_max = P.index(max(P))
        times = list(range(len(delta)))
        RL, RM, RR = read_reactions_3d(run_dir, times)
        if idx_max < len(RL):
            summary["R_L_kN"] = RL[idx_max]
            summary["R_M_kN"] = RM[idx_max]
            summary["R_R_kN"] = RR[idx_max]
    
    # 3D specific: read force and moment reactions
    force_reac = read_force_reactions_3d(run_dir)
    moment_reac = read_moment_reactions_3d(run_dir)
    
    if force_reac.get("supports"):
        summary["force_reactions"] = force_reac["supports"]
    if moment_reac.get("supports"):
        summary["moment_reactions"] = moment_reac["supports"]
    
    return summary


def _first_idx_abs_ge(values: list[float], limit: float) -> int | None:
    """Return first index where abs(values[i]) >= limit (None if never)."""
    if not values:
        return None
    for i, v in enumerate(values):
        try:
            if abs(float(v)) >= limit:
                return i
        except Exception:
            continue
    return None


def _first_idx_le(values: list[float], limit: float) -> int | None:
    """Return first index where values[i] <= limit (None if never)."""
    if not values:
        return None
    for i, v in enumerate(values):
        try:
            if float(v) <= limit:
                return i
        except Exception:
            continue
    return None




def extract_failure_sequence_3d(run_dir, params=None):
    """    Mesh-insensitive forensic timeline (3D).

    This implementation intentionally **does not** rely on point stress/strain gauges
    inside the plate or concrete (those recorders were removed).

    It uses only:
      1) Global P–Δ curve (curve_disp.out / curve_load.out)
      2) First-row bolt slip envelope (bolt_firstrow_def.out)

    Returns a small JSON-safe dict with key events (yield estimate / peak / slip limit / drop).
    """
    from pathlib import Path
    import numpy as np

    run_path = Path(run_dir)
    params = params or {}
    analysis = params.get('analysis') or {}

    # User-tunable (safe defaults)
    slip_limit_mm = float(
        analysis.get('bolt_slip_limit_mm')
        or analysis.get('bolt_shear_slip_limit_mm')
        or 5.0
    )
    drop_ratio = float(analysis.get('post_peak_drop_ratio') or 0.80)  # 0.80 => 20% drop

    # --- Global curve ---
    try:
        delta_mm, P_kN, _diag = read_p_delta_3d(
            run_path,
            which='L',
            make_positive=True,
            pref_total_N=analysis.get('pref_total_N'),
        )
    except Exception as e:
        return {
            'version': 'global_v1',
            'failure_mode': 'NO_DATA',
            'events': [],
            'note': f'Failed to read P-Δ curve: {e}',
        }

    # Convert to plain python lists (JSON-safe)
    try:
        delta = [float(x) for x in (delta_mm.tolist() if hasattr(delta_mm, 'tolist') else list(delta_mm))]
        P = [float(x) for x in (P_kN.tolist() if hasattr(P_kN, 'tolist') else list(P_kN))]
    except Exception:
        delta = list(map(float, delta_mm))
        P = list(map(float, P_kN))

    n = min(len(delta), len(P))
    delta = delta[:n]
    P = P[:n]

    if n < 2:
        return {
            'version': 'global_v1',
            'failure_mode': 'NO_DATA',
            'events': [],
            'note': 'Insufficient curve data',
        }

    # --- Bolt slip envelope (optional) ---
    bolt = read_bolt_firstrow_slip_3d(run_path)
    slip_series = bolt.get('slip_mm_series') or []
    slip = [float(x) for x in slip_series[:n]] if slip_series else []

    # --- Peak ---
    i_peak = max(range(n), key=lambda i: P[i])
    P_peak = float(P[i_peak])
    d_peak = float(delta[i_peak])

    # --- Initial stiffness (median of first few slopes) ---
    slopes = []
    for i in range(1, min(n, 6)):
        dd = delta[i] - delta[i - 1]
        if abs(dd) > 1e-12:
            slopes.append((P[i] - P[i - 1]) / dd)
    k0 = float(np.median(slopes)) if slopes else 0.0

    # --- Yield estimate: first notable stiffness drop after a meaningful load level ---
    i_yield = None
    if k0 > 0 and P_peak > 0:
        for i in range(1, n):
            dd = delta[i] - delta[i - 1]
            if abs(dd) <= 1e-12:
                continue
            k_i = (P[i] - P[i - 1]) / dd
            if (P[i] >= 0.15 * P_peak) and (k_i <= 0.70 * k0):
                i_yield = i
                break

    # --- Slip limit event (optional) ---
    i_slip = None
    if slip:
        for i in range(n):
            if slip[i] >= slip_limit_mm:
                i_slip = i
                break

    # --- Post-peak drop event ---
    i_drop = None
    if P_peak > 0:
        for i in range(i_peak + 1, n):
            if (P[i] <= drop_ratio * P_peak) and (delta[i] >= d_peak + 0.1):
                i_drop = i
                break

    events = []

    def _add(name, idx):
        if idx is None:
            return
        ev = {
            'name': name,
            'i': int(idx),
            'delta_mm': float(delta[idx]),
            'P_kN': float(P[idx]),
        }
        if slip:
            ev['bolt_slip_mm'] = float(slip[idx])
        events.append(ev)

    _add('yield_est', i_yield)
    _add('peak', i_peak)
    _add('bolt_slip_limit', i_slip)
    _add('post_peak_drop', i_drop)
    _add('end', n - 1)
    events.sort(key=lambda e: e['i'])

    # --- Suggested failure mode ---
    failure_mode = 'UNDETERMINED'
    if i_slip is not None and (i_drop is None or i_slip <= i_drop):
        failure_mode = 'BOLT_SLIP'
    elif i_drop is not None:
        failure_mode = 'POST_PEAK_SOFTENING'

    return {
        'version': 'global_v1',
        'failure_mode': failure_mode,
        'slip_limit_mm': slip_limit_mm,
        'post_peak_drop_ratio': drop_ratio,
        'peak_P_kN': P_peak,
        'peak_delta_mm': d_peak,
        'n_points': int(n),
        'events': events,
    }




def summarize_3d_advanced(run_dir: str | Path, params: dict | None = None) -> dict:
    """Summary for AI / research export.

    NOTE: Point stress/strain gauges (plate/concrete fibers) were removed on purpose
    because they are mesh-sensitive and easy to misinterpret.

    This advanced summary keeps a robust set of quantities:
    - Global P-Δ series + peaks
    - First-row bolt slip envelope
    - A mesh-insensitive event timeline (yield estimate / peak / slip limit / post-peak drop)

    For backward compatibility with older pipelines, strain-related extrema keys are
    kept but set to None.
    """
    run_dir = Path(run_dir)
    params = params or {}

    base = summarize_3d(run_dir)

    # Global curve
    delta_mm, P_kN, _ = read_p_delta_3d(run_dir)

    # Bolt slip envelope (first-row max)
    bolt = read_bolt_firstrow_slip_3d(run_dir)

    # Timeline (global + bolt)
    seq = extract_failure_sequence_3d(run_dir, params=params)

    advanced = dict(base)
    advanced.update({
        "timeline_data": seq,

        # ---- Robust bolt metrics ----
        "bolt_slip_max_mm": float(bolt.get("max_slip_mm", 0.0) or 0.0),
        "bolt_slip_at_peak_mm": float(bolt.get("slip_at_peak_mm", 0.0) or 0.0),

        # ---- Keep series for AI/batch consumers ----
        "P_series_kN": [float(x) for x in (P_kN.tolist() if hasattr(P_kN, "tolist") else list(P_kN))],
        "delta_series_mm": [float(x) for x in (delta_mm.tolist() if hasattr(delta_mm, "tolist") else list(delta_mm))],

        # ---- Backward-compat keys (no longer computed) ----
        "max_plate_strain": None,
        "max_rebar_strain": None,
        "min_conc_strain": None,
    })

    return advanced
