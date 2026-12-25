"""
Numerical verification passes for runtime solver audits:
  - Post-hoc DAE residual sweep with Oettli-Prager row scaling
  - Guarded SUNDIALS IDA differential cross-check
  - All-parameter discrete adjoint sensitivity scan
  - Clamp saturation watchpoints and step health grading
"""

from typing import Dict, Any, List, Optional
import numpy as np


def grade_audit(checks: Dict[str, Any], static_audit: Optional[Dict[str, Any]]) -> List[str]:
    """Single source of truth for reducing runtime and static audit checks into status tokens."""
    statuses = [c.get("status", "PASS") for c in checks.values()]
    if static_audit:
        if "cpr_jvp_probe_passed" in static_audit:
            statuses.append("PASS" if static_audit["cpr_jvp_probe_passed"] else "WARN")
        ledger = static_audit.get("boundary_ledger", [])
        if any(e.get("implicit_zero_flux_faces") for e in ledger):
            statuses.append("WARN")
        if any(e.get("missing_gauge_anchor") for e in ledger):
            statuses.append("WARN")
        ic = static_audit.get("ic_health")
        if ic is not None:
            statuses.append("PASS" if ic.get("ic_converged", False) else "FAIL")
            j_max, j_min = ic.get("init_jac_max", 0.0), ic.get("init_jac_min", 0.0)
            if j_min > 0.0 and j_max > 0.0 and (j_max / j_min) > 1e20:
                statuses.append("WARN")
    return statuses


def reduce_status(statuses: List[str]) -> str:
    if "FAIL" in statuses:
        return "FAIL"
    if "WARN" in statuses:
        return "WARN"
    return "PASS"


def check_dae_residuals(manifest: Any, traj: Optional[Dict[str, Any]], parameters: Dict[str, float]) -> Dict[str, Any]:
    if not (traj and "_micro_y" in traj and len(traj["_micro_y"]) > 0):
        return {"status": "SKIP", "reason": "No microstep tape recorded"}

    n_states = manifest.layout.n_states
    micro_y = traj["_micro_y"]
    micro_ydot = traj["_micro_ydot"]
    micro_t = traj["_micro_t"]
    p_traj = traj["_p_traj"]
    m_list = manifest.layout.get_mesh_data()

    n_micro = len(micro_t)
    stride = 1 if n_micro <= 50000 else max(1, n_micro // 50000)
    sample_indices = range(0, n_micro, stride)
    id_arr = np.asarray(manifest.id_arr, dtype=np.float64)

    eq_tol = 1e-4 * np.max(np.abs(micro_y), axis=0) + 1e-6
    if hasattr(manifest, "evaluate_jacobian_triplets"):
        probe_pts = sorted({min(1, n_micro - 1), n_micro // 2, n_micro - 1})
        row_tol_max = np.full(n_states, 1e-8, dtype=np.float64)
        for pt in probe_pts:
            y_pt = micro_y[pt]
            ydot_pt = micro_ydot[pt]
            col_scale = 1e-4 * (np.abs(y_pt) + np.abs(ydot_pt)) + 1e-6
            pt_overrides = {
                p_name: float(p_traj[pt, off])
                for p_name, (off, _) in manifest.layout.param_offsets.items()
            } if p_traj.shape[1] == manifest.layout.p_length else parameters
            for c_j in (0.0, 1.0):
                r_j, c_j_idx, v_j = manifest.evaluate_jacobian_triplets(
                    y_pt.tolist(), ydot_pt.tolist(), c_j, pt_overrides
                )
                if v_j:
                    r_arr = np.asarray(r_j, dtype=np.intp)
                    c_arr = np.asarray(c_j_idx, dtype=np.intp)
                    v_arr = np.abs(np.asarray(v_j, dtype=np.float64))
                    tol_pt = np.bincount(r_arr, weights=v_arr * col_scale[c_arr], minlength=n_states)
                    row_tol_max = np.maximum(row_tol_max, tol_pt)
        eq_tol = np.maximum(eq_tol, row_tol_max)

    max_res = 0.0
    max_wrms = 0.0
    max_res_state = ""
    sum_res = 0.0
    worst_res_t = 0.0
    count = 0
    top_offenders: List[Dict[str, Any]] = []

    for idx in sample_indices:
        y_step = micro_y[idx].tolist()
        ydot_step = micro_ydot[idx].tolist()
        p_step = p_traj[idx].tolist()
        res_vec = manifest.native_lib.evaluate_residual(y_step, ydot_step, p_step, m_list)
        res_arr = np.abs(res_vec)
        if idx == 0:
            res_arr = np.where(id_arr < 0.5, res_arr, 0.0)

        local_weighted = res_arr / eq_tol
        local_max_idx = int(np.argmax(local_weighted))
        local_max = float(res_arr[local_max_idx])
        local_max_w = float(local_weighted[local_max_idx])

        sum_res += float(np.mean(res_arr))
        count += 1
        if local_max_w > max_wrms:
            max_wrms = local_max_w
            max_res = local_max
            worst_res_t = float(micro_t[idx])
            max_res_state = manifest.layout.get_state_name(local_max_idx)

        if len(top_offenders) < 5 or local_max_w > top_offenders[-1]["wrms"]:
            top_offenders.append({
                "time": float(micro_t[idx]),
                "state": manifest.layout.get_state_name(local_max_idx),
                "residual": local_max,
                "wrms": local_max_w,
            })
            top_offenders.sort(key=lambda x: x["wrms"], reverse=True)
            if len(top_offenders) > 5:
                top_offenders.pop()

    res_st = "PASS" if max_wrms <= 2.0 else ("WARN" if max_wrms <= 20.0 else "FAIL")
    return {
        "status": res_st,
        "max_residual": max_res,
        "max_wrms_residual": max_wrms,
        "mean_residual": (sum_res / count) if count > 0 else 0.0,
        "worst_time": worst_res_t,
        "worst_state": max_res_state,
        "samples": count,
        "top_offenders": top_offenders,
    }


def check_sundials_cross_check(
    engine: Any,
    manifest: Any,
    result: Any,
    parameters: Dict[str, float],
    protocol: Any,
    t_span: tuple,
    t_eval: Optional[np.ndarray],
    rel_tol: Optional[float],
    abs_tol: Optional[float],
) -> Dict[str, Any]:
    n_states = manifest.layout.n_states
    bw = manifest.jacobian_bandwidth
    if engine.solver_backend != "native":
        return {"status": "SKIP", "reason": "solver_backend is already sundials"}
    if n_states > 1500:
        return {"status": "SKIP", "reason": f"n_states ({n_states}) > 1500 (guards dense matrix blowup)"}
    if bw == -1:
        return {"status": "SKIP", "reason": "Matrix-Free GMRES mesh (unsupported by SUNDIALS wrapper)"}

    try:
        from ion_flux.runtime.backends import dispatch_native
        sund_raw = dispatch_native(
            manifest=manifest,
            y0=[0.0] * n_states,
            ydot0=[0.0] * n_states,
            parameters=[parameters],
            t_eval=t_eval if t_eval is not None else np.linspace(t_span[0], t_span[1], 100),
            protocols=[protocol] if protocol is not None else None,
            solver_backend="sundials",
            requires_grad=None,
            max_workers=1,
            spatial_threads=1,
            show_progress=False,
            v_idx=-1,
            rel_tol=rel_tol,
            abs_tol=abs_tol,
        )
        t_sund, y_sund, _, _, _ = sund_raw[0]
        t_nat = result._data["Time [s]"]

        v_info = manifest.layout.find_voltage_state()
        target_var = v_info[0] if (v_info is not None and v_info[0] in result._data) else None
        if target_var and v_info is not None:
            v_nat = result._data[target_var]
            v_s = y_sund[:, v_info[1]]
            v_s_interp = np.interp(t_nat, t_sund, v_s)
            start_k = 1 if len(t_nat) > 2 else 0
            diff_mv = (v_nat[start_k:] - v_s_interp[start_k:]) * 1000.0
            rmse_mv = float(np.sqrt(np.mean(diff_mv ** 2)))
            max_diff_mv = float(np.max(np.abs(diff_mv)))
            s_st = "PASS" if rmse_mv < 1.0 else ("WARN" if rmse_mv < 10.0 else "FAIL")
            return {
                "status": s_st,
                "target_var": target_var,
                "rmse_mv": rmse_mv,
                "max_diff_mv": max_diff_mv,
            }
        return {"status": "PASS", "note": "SUNDIALS run completed cleanly"}
    except Exception as e:
        return {"status": "WARN", "reason": f"SUNDIALS run failed: {e}"}


def check_parameter_sensitivities(manifest: Any, traj: Optional[Dict[str, Any]], parameters: Dict[str, float]) -> Dict[str, Any]:
    if not (traj and "_micro_y" in traj and len(traj["_micro_y"]) > 0):
        return {"status": "SKIP", "error": "No trajectory tape"}

    try:
        from ion_flux._core import discrete_adjoint_native
        from ion_flux.runtime.backends.ffi_types import CprInput
        bw = manifest.jacobian_bandwidth
        y_traj = np.ascontiguousarray(traj["_micro_y"], dtype=np.float64)
        ydot_traj = np.ascontiguousarray(traj["_micro_ydot"], dtype=np.float64)
        t_eval_arr = np.ascontiguousarray(traj["_micro_t"], dtype=np.float64)
        p_traj = np.ascontiguousarray(traj["_p_traj"], dtype=np.float64)
        m_list = np.ascontiguousarray(manifest.layout.get_mesh_data(), dtype=np.float64)
        id_arr = np.ascontiguousarray(manifest.id_arr, dtype=np.float64)

        dl_dy = np.zeros_like(y_traj)

        v_info = manifest.layout.find_voltage_state()
        i_info = None
        for i_cand in ("i_app", "I_app", "I"):
            if i_cand in manifest.layout.state_offsets:
                i_info = (i_cand, manifest.layout.state_offsets[i_cand][0])
                break

        if len(t_eval_arr) > 1:
            dt = np.zeros_like(t_eval_arr)
            dt[1:] = np.diff(t_eval_arr)
            total_t = max(float(t_eval_arr[-1] - t_eval_arr[0]), 1e-12)
            w_t = dt / total_t
        else:
            w_t = np.ones(len(t_eval_arr), dtype=np.float64)

        if v_info is not None:
            v_name, v_off = v_info
            v_traj = y_traj[:, v_off]
            v_scale = max(float(np.max(np.abs(v_traj))), 1e-6)
            dl_dy[:, v_off] = w_t * v_traj / (v_scale ** 2)
            qoi_val = 0.5 * float(np.sum(w_t * ((v_traj / v_scale) ** 2)))
            qoi_name = f"{v_name}(L2)"
            if i_info is not None:
                i_name, i_off = i_info
                i_traj = y_traj[:, i_off]
                i_scale = max(float(np.max(np.abs(i_traj))), 1e-6)
                dl_dy[:, i_off] = w_t * i_traj / (i_scale ** 2)
                qoi_val += 0.5 * float(np.sum(w_t * ((i_traj / i_scale) ** 2)))
                qoi_name = f"{v_name}+{i_name}(L2)"
        else:
            y_scale = max(float(np.max(np.abs(y_traj))), 1e-6)
            dl_dy[:] = (w_t[:, None] * y_traj) / (y_scale ** 2)
            qoi_val = 0.5 * float(np.sum(w_t * np.sum((y_traj / y_scale) ** 2, axis=1)))
            qoi_name = "||y||_L2^2"

        p_grad = discrete_adjoint_native(
            manifest.lib_path, y_traj, ydot_traj,
            t_eval_arr, id_arr, p_traj, m_list, dl_dy, bw,
            CprInput.from_cache(manifest.cpr_cache), -1
        )
        p_grad_arr = np.asarray(p_grad)

        dead_params = []
        extreme_params = []
        sens_ranking = []

        for p_name, (off, _) in manifest.layout.param_offsets.items():
            if p_name.startswith("_term_"):
                continue
            p_val = parameters.get(p_name, manifest.default_parameters.get(p_name, 1.0))
            grad_val = float(p_grad_arr[off])
            if abs(p_val) > 0.0:
                norm_sens = (abs(p_val) / max(qoi_val, 1e-6)) * abs(grad_val)
                is_dead = norm_sens < 1e-10
            else:
                norm_sens = abs(grad_val)
                is_dead = abs(grad_val) < 1e-12
            sens_ranking.append((p_name, norm_sens, grad_val))
            if is_dead:
                dead_params.append(p_name)
            elif norm_sens > 1e4:
                extreme_params.append(p_name)

        sens_ranking.sort(key=lambda x: x[1], reverse=True)
        sens_st = "PASS"
        warnings = []
        if dead_params:
            sens_st = "WARN"
            warnings.append(f"Zero sensitivity detected on: {', '.join(dead_params)}")
        if extreme_params:
            sens_st = "WARN"
            warnings.append(f"Extreme sensitivity (>1e4) on: {', '.join(extreme_params)}")

        return {
            "status": sens_st,
            "qoi_name": qoi_name,
            "dead_params": dead_params,
            "extreme_params": extreme_params,
            "sens_ranking": sens_ranking,
            "warnings": warnings,
        }
    except Exception as e:
        return {"status": "WARN", "error": str(e)}


def check_clamp_watchpoints(
    manifest: Any,
    result: Any,
    traj: Optional[Dict[str, Any]],
    static_audit: Optional[Dict[str, Any]],
    parameters: Dict[str, float],
) -> Dict[str, Any]:
    if not (static_audit and static_audit.get("clamp_meta")):
        return {
            "status": "SKIP",
            "reason": "No clamps declared or compiled without audit_compiler=True",
        }

    n_states = manifest.layout.n_states
    clamp_meta = static_audit["clamp_meta"]
    t_times = result._data["Time [s]"]
    y_traj_raw = traj.get("_y_raw") if traj else None
    if y_traj_raw is None or len(y_traj_raw) != len(t_times):
        return {"status": "PASS", "active_clamps": []}

    lo_hits_map: Dict[int, List[tuple]] = {wp["index"]: [] for wp in clamp_meta}
    hi_hits_map: Dict[int, List[tuple]] = {wp["index"]: [] for wp in clamp_meta}
    stride_step = 1 if len(t_times) <= 500 else max(1, len(t_times) // 500)
    ydot_zero = [0.0] * n_states

    for s_i in range(0, len(t_times), stride_step):
        audit_obs = manifest.evaluate_audit_observables(y_traj_raw[s_i].tolist(), ydot_zero, parameters)
        for wp in clamp_meta:
            idx_w = wp["index"]
            hi_slot = wp["upper_slot"]
            if len(audit_obs) > hi_slot:
                frac_lo = audit_obs[wp["lower_slot"]]
                frac_hi = audit_obs[hi_slot]
                if frac_lo > 0.0:
                    lo_hits_map[idx_w].append((float(t_times[s_i]), float(frac_lo)))
                if frac_hi > 0.0:
                    hi_hits_map[idx_w].append((float(t_times[s_i]), float(frac_hi)))

    active_clamps = []
    for wp in clamp_meta:
        idx_w = wp["index"]
        lo_h = lo_hits_map[idx_w]
        hi_h = hi_hits_map[idx_w]
        if lo_h or hi_h:
            active_clamps.append({
                "label": wp["label"],
                "state": wp["state"],
                "domain": wp["domain"],
                "lo_hits_max_pct": max([h[1] for h in lo_h], default=0.0) * 100.0,
                "hi_hits_max_pct": max([h[1] for h in hi_h], default=0.0) * 100.0,
                "lo_t_range": (lo_h[0][0], lo_h[-1][0]) if lo_h else None,
                "hi_t_range": (hi_h[0][0], hi_h[-1][0]) if hi_h else None,
            })
    return {
        "status": "WARN" if active_clamps else "PASS",
        "active_clamps": active_clamps,
    }


def check_step_health(diag: Dict[str, Any]) -> Dict[str, Any]:
    frozen = diag.get("realtime_frozen_steps", 0)
    total_steps = diag.get("total_steps", 0)
    rejected = diag.get("rejected_steps", 0)
    rej_ratio = diag.get("step_rejection_ratio", 0.0)
    trace_dt = diag.get("trace_dt", [])
    min_dt = float(min(trace_dt)) if trace_dt else None

    health_status = "PASS"
    health_notes = []
    if frozen > 0:
        health_status = "FAIL"
        health_notes.append(f"{frozen} steps frozen due to Newton divergence in realtime mode")
    elif rej_ratio > 0.2:
        health_status = "WARN"
        health_notes.append(f"High step rejection ratio: {rej_ratio:.1%}")

    return {
        "status": health_status,
        "total_steps": total_steps,
        "accepted_steps": diag.get("accepted_steps", 0),
        "rejected_steps": rejected,
        "realtime_frozen_steps": frozen,
        "min_dt": min_dt,
        "notes": health_notes,
    }


def collect_solver_audit_checks(
    engine: Any,
    result: Any,
    parameters: Dict[str, float],
    protocol: Any,
    t_span: tuple,
    t_eval: Optional[np.ndarray],
    rel_tol: Optional[float],
    abs_tol: Optional[float],
) -> Dict[str, Any]:
    manifest = engine.manifest
    static_audit = (
        engine.audit_compiler_report()
        if getattr(engine, "audit_compiler", False)
        else getattr(manifest, "static_audit", None)
    )
    traj = result.trajectory
    trans = result.diagnostics.get("sequence_transitions", [])

    checks = {
        "dae_residual": check_dae_residuals(manifest, traj, parameters),
        "sundials_cross_check": check_sundials_cross_check(
            engine, manifest, result, parameters, protocol, t_span, t_eval, rel_tol, abs_tol
        ),
        "parameter_sensitivity": check_parameter_sensitivities(manifest, traj, parameters),
        "numerical_guardrails": check_clamp_watchpoints(manifest, result, traj, static_audit, parameters),
        "sequence_transitions": (
            {"status": "PASS", "transitions": trans}
            if trans else {"status": "SKIP", "reason": "Continuous solve (no Sequence protocol)"}
        ),
        "step_health": check_step_health(result.diagnostics),
    }

    provenance = {
        "solver_backend": engine.solver_backend,
        "rel_tol": rel_tol if rel_tol is not None else 1e-6,
        "abs_tol": abs_tol if abs_tol is not None else 1e-8,
        "cpp_sha256": (static_audit or {}).get("cpp_sha256", ""),
        "toolchain": (static_audit or {}).get("toolchain", {}),
    }

    return {
        "model_name": type(engine.model).__name__ if engine.model else "Model",
        "n_states": manifest.layout.n_states,
        "n_params": manifest.layout.n_params,
        "checks": checks,
        "static_audit": static_audit,
        "provenance": provenance,
    }
