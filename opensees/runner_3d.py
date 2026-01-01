# -*- coding: utf-8 -*-
"""
Runner for 3D OpenSees analysis.

3D Model characteristics:
- ndm = 3, ndf = 6 (Ux, Uy, Uz, Rx, Ry, Rz)
- Uses tcl_builder_3d.py for model generation
- Uses post_3d.py for results processing
"""
from __future__ import annotations

import json
import os
import subprocess
import traceback
from datetime import datetime
from pathlib import Path
from typing import Optional, Dict, Any

from .tcl_builder_3d import build_two_span_pointload_tcl_3d
from .post_3d import (
    read_p_delta_3d,
    read_reactions_3d,
    read_mphi_3d,
    read_mphi_3d_series,
    summarize_3d,
    read_force_reactions_3d,
    read_moment_reactions_3d,
    read_node_displacements_3d,
    read_node_rotations_3d,
    read_bolt_firstrow_slip_3d,
    extract_failure_sequence_3d,
)

from .post import calculate_moment_redistribution


def _read_disp_times_3d(run_dir: Path, which: str = "L") -> list[float]:
    """Read time column from displacement output safely (3D).

    Returns a list of pseudo-time values (lambda for Arc-Length) from:
    - results/curve_disp.out (preferred), or
    - results/disp_<which>.out
    """
    disp_file = run_dir / "results" / "curve_disp.out"
    if not disp_file.exists():
        disp_file = run_dir / "results" / f"disp_{which}.out"
    if not disp_file.exists():
        return []

    times: list[float] = []
    try:
        for line in disp_file.read_text(encoding="utf-8", errors="ignore").splitlines():
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split()
            if len(parts) < 2:
                continue
            try:
                times.append(float(parts[0]))
            except (ValueError, TypeError):
                # Ignore malformed rows but don't kill the run
                continue
    except Exception as e:
        print(f"   [Warning] Could not read displacement times from {disp_file.name}: {e}")
        return []

    return times

def _summarize_mphi(phi_list: list, M_list: list) -> dict:
    """Summarize M-phi curve."""
    if not phi_list or not M_list:
        return {"phi_max": 0.0, "M_max": 0.0, "n_points": 0}
    return {
        "phi_max": max(abs(p) for p in phi_list) if phi_list else 0.0,
        "M_max": max(abs(m) for m in M_list) if M_list else 0.0,
        "n_points": len(phi_list)
    }


def _read_matrix_txt(path: Path):
    """Read whitespace-delimited numeric text file into a list of float rows."""
    try:
        if not path.exists():
            return []
        rows = []
        with path.open("r", encoding="utf-8", errors="ignore") as f:
            for ln in f:
                ln = ln.strip()
                if not ln or ln.startswith("#"):
                    continue
                try:
                    rows.append([float(x) for x in ln.split()])
                except Exception:
                    continue
        return rows
    except Exception:
        return []


def harvest_forensic_metrics(run_dir: Path, params: dict | None = None) -> dict:
    """Harvest max/min metrics from results/forensic recorders.

    Returns a flat dict (JSON-friendly scalars).
    """
    params = params or {}
    beam = params.get("beam", {}) if isinstance(params, dict) else {}
    try:
        h = float(beam.get("h", 0.0))
    except Exception:
        h = 0.0
    try:
        t_slab = float(beam.get("t_slab", 0.0))
    except Exception:
        t_slab = 0.0
    h_total = h + (t_slab if t_slab > 0 else 0.0)

    forensic_dir = Path(run_dir) / "results" / "forensic"

    metrics = {
        "Rebar_Max_Stress_MPa": 0.0,
        "Rebar_Max_Strain": 0.0,
        "Bolt_Max_Shear_kN": 0.0,
        "Bolt_Max_Slip_mm": 0.0,
        "Bolt_Max_Tension_kN": 0.0,
        "Conc_Min_Strain": 0.0,
        "Conc_Max_Comp_Disp_mm": 0.0,  # computed proxy: |eps_c,min| * h_total
    }

    # --- Rebar (top fibers) ---
    for fn in ("rebar_topL_ss.out", "rebar_topR_ss.out"):
        rows = _read_matrix_txt(forensic_dir / fn)
        for r in rows:
            if len(r) >= 3:
                stress, strain = r[-2], r[-1]
                metrics["Rebar_Max_Stress_MPa"] = max(metrics["Rebar_Max_Stress_MPa"], abs(stress))
                metrics["Rebar_Max_Strain"] = max(metrics["Rebar_Max_Strain"], abs(strain))

    # --- Concrete (top cover fiber) ---
    rows = _read_matrix_txt(forensic_dir / "conc_top_ss.out")
    conc_min_strain = None
    for r in rows:
        if len(r) >= 3:
            strain = r[-1]
            if conc_min_strain is None or strain < conc_min_strain:
                conc_min_strain = strain
    if conc_min_strain is not None:
        metrics["Conc_Min_Strain"] = float(conc_min_strain)
        if h_total > 0:
            metrics["Conc_Max_Comp_Disp_mm"] = abs(float(conc_min_strain)) * float(h_total)

    # --- Representative bolt force/deformation ---
    force_rows = _read_matrix_txt(forensic_dir / "bolt_force.out")
    for r in force_rows:
        # Expect: time Fx Fy Fz (may include more columns)
        if len(r) >= 4:
            fx, fy, fz = r[1], r[2], r[3]
            shear = (fx**2 + fz**2) ** 0.5
            metrics["Bolt_Max_Shear_kN"] = max(metrics["Bolt_Max_Shear_kN"], abs(shear) / 1000.0)
            metrics["Bolt_Max_Tension_kN"] = max(metrics["Bolt_Max_Tension_kN"], abs(fy) / 1000.0)

    def_rows = _read_matrix_txt(forensic_dir / "bolt_def.out")
    for r in def_rows:
        # Expect: time dx dy dz (may include more)
        if len(r) >= 4:
            dx, dy, dz = r[1], r[2], r[3]
            slip = (dx**2 + dz**2) ** 0.5
            metrics["Bolt_Max_Slip_mm"] = max(metrics["Bolt_Max_Slip_mm"], abs(slip))
        elif len(r) == 3:
            dx, dy = r[1], r[2]
            slip = (dx**2 + dy**2) ** 0.5
            metrics["Bolt_Max_Slip_mm"] = max(metrics["Bolt_Max_Slip_mm"], abs(slip))

    return metrics

def run_opensees_3d(
    params: Dict[str, Any],
    exe_path: str | Path,
    results_root: str | Path = "results",
    tcl_library: Optional[Path] = None
) -> Dict[str, Any]:
    """
    Run 3D OpenSees analysis.
    
    This function:
    1. Creates run directory
    2. Builds 3D TCL model using tcl_builder_3d.py
    3. Runs OpenSees
    4. Reads results using post_3d.py
    
    Parameters:
    -----------
    params : dict
        Analysis parameters (geometry, materials, loads, etc.)
    exe_path : str or Path
        Path to OpenSees executable
    results_root : str or Path
        Root directory for results
    tcl_library : Path, optional
        Path to TCL library
        
    Returns:
    --------
    dict : Analysis results including:
        - delta_mm: displacement history (vertical Y)
        - P_kN: load history
        - Rleft_kN, Rmid_kN, Rright_kN: vertical reactions
        - mphi: moment-curvature data
        - force_reactions: 3D force reactions at supports
        - moment_reactions: 3D moment reactions at supports
        - model_dim: "3D"
    """
    exe = Path(exe_path)
    if not exe.exists():
        raise FileNotFoundError(f"OpenSees executable not found: {exe}")
    
    results_root = Path(results_root)
    results_root.mkdir(parents=True, exist_ok=True)
    
    # Create unique run directory
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir = results_root / f"run_3d_{stamp}"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "results").mkdir(exist_ok=True)
    
    # Save params with model dimension marker
    params_with_dim = params.copy()
    params_with_dim["analysis"] = params_with_dim.get("analysis", {}).copy()
    params_with_dim["analysis"]["model_dim"] = "3D"
    (run_dir / "meta.json").write_text(json.dumps(params_with_dim, indent=2), encoding="utf-8")
    
    # Build 3D TCL model
    tcl_path = run_dir / "model.tcl"
    print(f"[3D Analysis] Building TCL model...")
    build_info = build_two_span_pointload_tcl_3d(params, str(tcl_path))

    # ---- Sync meta.json with *actual* plate geometry used in builder ----
    try:
        meta_path = run_dir / "meta.json"
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        beam = meta.get("beam", {}) or {}
        plate = meta.get("plate", {}) or {}
        b = float(beam.get("b", 250.0))
        t_side = float(plate.get("t_side", 0.0))
        bp_in = float(plate.get("bp", b))
        bp_used = float(b + 2.0 * t_side)
        plate["bp_in"] = bp_in
        plate["bp_used"] = bp_used
        meta["plate"] = plate
        meta.setdefault("analysis", {})
        meta["analysis"]["build_info"] = build_info
        meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")
    except Exception as e:
        print(f"   [Warning] Could not write model_meta.json: {e}")

    
    print(f"[3D Analysis] TCL file: {tcl_path}")
    print(f"[3D Analysis] Run directory: {run_dir}")
    print(f"[3D Analysis] Running OpenSees...")
    
    # Setup environment
    env = os.environ.copy()
    if tcl_library:
        env["TCL_LIBRARY"] = str(tcl_library)
    env["RESULTS_DIR"] = str((run_dir / "results").resolve())
    
    # Run OpenSees
    proc = subprocess.run(
        [str(exe.resolve()), "model.tcl"],
        cwd=str(run_dir),
        env=env,
        capture_output=True,
        text=True,
    )
    
    # Save logs
    (run_dir / "opensees_stdout.txt").write_text(proc.stdout or "", encoding="utf-8")
    (run_dir / "opensees_stderr.txt").write_text(proc.stderr or "", encoding="utf-8")
    
    print(f"[3D Analysis] Return code: {proc.returncode}")
    if proc.stderr:
        print(f"[3D Analysis] STDERR:\n{proc.stderr[:500]}")
    
    # Check for errors
    if proc.returncode != 0:
        raise RuntimeError(
            f"3D OpenSees analysis failed (return code {proc.returncode}).\n"
            f"Check: {run_dir / 'opensees_stdout.txt'}"
        )
    
    # Check output files
    disp_file = run_dir / "results" / "curve_disp.out"
    if not disp_file.exists():
        disp_file = run_dir / "results" / "Node_displacements.out"
    if not disp_file.exists():
        results_folder = run_dir / "results"
        if results_folder.exists():
            files = list(results_folder.iterdir())
            print(f"[3D Analysis] Files in results: {[f.name for f in files]}")
        raise RuntimeError(
            f"3D OpenSees ran but no output files created.\n"
            f"Run dir: {run_dir}"
        )
    
    # Check if analysis produced meaningful results
    disp_content = disp_file.read_text().strip()
    n_lines = len(disp_content.split('\n')) if disp_content else 0
    print(f"[3D Analysis] Output has {n_lines} data lines")
    
    if n_lines < 2:
        stdout_content = (run_dir / "opensees_stdout.txt").read_text()
        error_msg = "3D Analysis failed at first step (convergence issue).\n"
        if "WARNING" in stdout_content:
            warnings = [line for line in stdout_content.split('\n') if 'WARNING' in line]
            error_msg += f"Warnings: {warnings[:5]}\n"
        raise RuntimeError(error_msg)
    
    # Read results using 3D post-processor
    try:
        load_span = str(params.get("analysis", {}).get("load_span", "Left")).strip().lower()
        n_load_nodes = 2 if load_span.startswith("b") else 1
        pref_total_N = float(n_load_nodes) * 1.0
        
        delta_mm, P_kN, pdiag = read_p_delta_3d(run_dir, which="L", pref_total_N=pref_total_N)
        delta_mm = [abs(x) for x in delta_mm]
        
        disp_times = _read_disp_times_3d(run_dir, which="L")
        if disp_times:
            Rl_kN, Rm_kN, Rr_kN = read_reactions_3d(run_dir, disp_times)
        else:
            Rl_kN, Rm_kN, Rr_kN = ([], [], [])
        
        mphi = read_mphi_3d(run_dir)
        summ = summarize_3d(run_dir)
        bolt_diag = read_bolt_firstrow_slip_3d(run_dir)
        # 3D specific: detailed reactions
        force_reac = read_force_reactions_3d(run_dir)
        moment_reac = read_moment_reactions_3d(run_dir)
        node_disp = read_node_displacements_3d(run_dir)
        node_rot = read_node_rotations_3d(run_dir)
        
    except Exception as e:
        raise RuntimeError(f"Failed to read 3D results: {e}\nCheck: {run_dir}")
    
    # M-phi summary
    hog = mphi.get('hogging', {}) or {}
    sag = mphi.get('sagging', {}) or {}
    hog_s = _summarize_mphi(hog.get('phi_1_per_mm', []), hog.get('M_kNm', []))
    sag_s = _summarize_mphi(sag.get('phi_1_per_mm', []), sag.get('M_kNm', []))
    
    out = {
        "run_dir": str(run_dir),
        "tcl_path": str(tcl_path),
        "model_dim": "3D",
        "delta_mm": delta_mm,
        "P_kN": P_kN,
        "pdiag": pdiag,
        "Rleft_kN": Rl_kN,
        "Rmid_kN": Rm_kN,
        "Rright_kN": Rr_kN,
        "mphi": mphi,
        "bolt_diag": bolt_diag,
        "mphi_hog_summary": hog_s,
        "mphi_sag_summary": sag_s,
        "node_ids": build_info.get("node_ids", {}),
        "coords": build_info.get("x", {}),
        "opensees_returncode": proc.returncode,
        # 3D specific outputs
        "force_reactions_3d": force_reac,
        "moment_reactions_3d": moment_reac,
        "node_displacements_3d": node_disp,
        "node_rotations_3d": node_rot,
    }

    # Detect early termination (the Tcl loop can stop without a non-zero return code)
    try:
        target_disp = abs(float(params.get("analysis", {}).get("target_disp_mm", 0.0)))
    except Exception:
        target_disp = 0.0
    

    delta_end = float(max(delta_mm) if delta_mm else 0.0)
    progress_ratio = (delta_end / target_disp) if target_disp > 1e-9 else 0.0

    # Early-stop detection: if the solver stops far from the requested target displacement,
    # treat the run as non-physical / non-converged for capacity comparison and AI calibration.
    terminated_early = (target_disp > 0.0) and (progress_ratio < 0.90)

    status = "SUCCESS"
    if not delta_mm:
        status = "FAIL_NO_STEPS"
    elif terminated_early:
        status = "EARLY_STOP"

    out["status"] = status
    out["completion_ratio"] = float(progress_ratio)
    out["target_disp_mm"] = float(target_disp)
    out["delta_end_mm"] = float(delta_end)
    out["terminated_early"] = bool(terminated_early)
    out["analysis_ok"] = (status == "SUCCESS")

    # ------------------------------------------------------------
    # Failure classification (NO local plate\/concrete stress\/strain gauges)
    # ------------------------------------------------------------
    try:
        analysis = params.get("analysis", {}) or {}
        bolt_slip_lim = float(analysis.get("bolt_slip_limit_mm") or analysis.get("bolt_shear_slip_limit_mm") or 4.0)

        max_bolt_slip = float(bolt_diag.get("max_slip_mm", 0.0) or 0.0)

        peak_P = float(max(P_kN) if P_kN else 0.0)
        peak_i = int(P_kN.index(peak_P)) if P_kN else 0
        end_P = float(P_kN[-1] if P_kN else 0.0)
        end_over_peak = (end_P / peak_P) if peak_P > 1e-12 else 1.0

        if status != "SUCCESS":
            failure_mode = "NUMERICAL_EARLY_STOP"
        elif max_bolt_slip > bolt_slip_lim:
            failure_mode = "BOLT_SHEAR_FIRST_ROW"
        elif peak_P > 0.0 and end_over_peak < 0.75 and delta_end > (delta_mm[peak_i] + 0.1):
            failure_mode = "POST_PEAK_SOFTENING"
        else:
            failure_mode = "NO_LIMIT_STATE_DETECTED"

        out["failure_mode"] = failure_mode
        out["diagnostics"] = {
            "max_bolt_slip_mm": max_bolt_slip,
            "bolt_slip_limit_mm": bolt_slip_lim,
            "peak_P_kN": peak_P,
            "end_over_peak": float(end_over_peak),
        }
    except Exception as e:
        out["failure_mode"] = "UNKNOWN"
        out["diagnostics"] = {"error": str(e)}

    if terminated_early:
        out["analysis_note"] = (
            f"Analysis terminated early (reached {delta_end:.3g} mm of target {target_disp:.3g} mm). "
            "Check opensees_stdout.txt for convergence warnings."
        )

    out.update(summ)

    # Moment redistribution diagnostic (β)
    try:
        # 1. Safe beam dict (could be None)
        beam_params = params.get("beam") or {}

        # 2. Resolve span from multiple legacy keys (priority order)
        raw_span = (
            beam_params.get("span_L_mm")
            or beam_params.get("span_mm")
            or beam_params.get("span_L")
            or 0.0
        )

        span_L_mm = float(raw_span)

        if span_L_mm <= 0.0:
            print("   [Warning] Span length is 0.0 or negative! Moment redistribution skipped.")
        else:
            out["moment_redistribution"] = calculate_moment_redistribution(
                run_dir,
                span_L_mm=span_L_mm,
                load_span=str(params.get("analysis", {}).get("load_span", "Both")),
            )

    except Exception as e:
        print(f"   [Warning] Could not compute moment redistribution: {e}")
    # Forensic timeline (AI-ready)
    run_path = Path(run_dir)
    out["timeline_data"] = None

    try:
        # extract_failure_sequence_3d is designed to read from run_dir itself.
        out["timeline_data"] = extract_failure_sequence_3d(run_path, params=params)
        print(f"   >> Timeline extracted successfully for {run_path.name}")
    except Exception as e:
        print(f"   [!] WARNING: Failed to extract forensic timeline for {run_path.name}: {e}")
        out["timeline_data"] = None

    # Persist a compact summary (useful for dataset building / ML)
    try:
        summary_path = run_path / "result_summary.json"

        # --- Forensic metrics (fiber/bolt sensors) ---
        forensic = harvest_forensic_metrics(run_path, params=params)
        out["forensic_metrics"] = forensic

        compact = {

            "status": out.get("status", "Unknown"),
            "completion_ratio": out.get("completion_ratio", 0.0),
            "peak_P_kN": out.get("peak_P_kN", 0.0),
            "peak_delta_mm": out.get("peak_delta_mm", 0.0),
            "failure_mode": out.get("failure_mode", "None"),
            "analysis_note": out.get("analysis_note"),
            "diagnostics": out.get("diagnostics"),
            "moment_redistribution": out.get("moment_redistribution", {}),
            "timeline_data": out.get("timeline_data"),
            "warnings": out.get("warnings", []),
        }
        compact.update(forensic)

        def _json_safe(o):
            try:
                import numpy as np
                if isinstance(o, (np.integer,)):
                    return int(o)
                if isinstance(o, (np.floating,)):
                    return float(o)
                if isinstance(o, (np.ndarray,)):
                    return o.tolist()
            except Exception:
                pass
            return str(o)

        summary_path.write_text(json.dumps(compact, indent=2, default=_json_safe), encoding="utf-8")

    except Exception as e:
        print(f"   [!] Error saving summary JSON: {e}")    
    print(f"[3D Analysis] Completed successfully!")
    print(f"[3D Analysis] Max deflection: {max(delta_mm) if delta_mm else 0:.2f} mm")
    print(f"[3D Analysis] Max load: {max(P_kN) if P_kN else 0:.2f} kN")
    
    return out
