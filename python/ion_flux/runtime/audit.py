"""
Runtime Solver Audit Suite.

Executes post-hoc trajectory verification, guarded differential cross-checks,
all-parameter sensitivity scans, clamp saturation detection, and sequence transition audits.
"""

import contextvars
import json
from typing import Dict, Any, List, Optional
import numpy as np

from ion_flux.runtime.audit_checks import (
    grade_audit,
    reduce_status,
    collect_solver_audit_checks,
)


_AUDIT_CONTEXT: contextvars.ContextVar[Optional["AuditSession"]] = contextvars.ContextVar(
    "ion_flux_audit_context", default=None
)


def get_active_audit() -> Optional["AuditSession"]:
    """Returns the currently active AuditSession context, if any."""
    return _AUDIT_CONTEXT.get()


class SolverAuditReport:
    """Structured scorecard and verification data produced by solve(..., audit_solver=True)."""

    def __init__(
        self,
        model_name: str,
        n_states: int,
        n_params: int,
        checks: Dict[str, Any],
        static_audit: Optional[Dict[str, Any]] = None,
        provenance: Optional[Dict[str, Any]] = None,
    ):
        self.model_name = model_name
        self.n_states = n_states
        self.n_params = n_params
        self.checks = checks
        self.static_audit = static_audit or {}
        self.provenance = provenance or {}

    def _all_statuses(self) -> List[str]:
        return grade_audit(self.checks, self.static_audit)

    @property
    def passed(self) -> bool:
        return "FAIL" not in self._all_statuses()

    @property
    def status(self) -> str:
        return reduce_status(self._all_statuses())

    def to_dict(self) -> Dict[str, Any]:
        return {
            "model_name": self.model_name,
            "n_states": self.n_states,
            "n_params": self.n_params,
            "status": self.status,
            "passed": self.passed,
            "provenance": self.provenance,
            "checks": self.checks,
            "static_audit": self.static_audit,
        }

    def to_json(self, path: Optional[str] = None) -> str:
        payload = json.dumps(self.to_dict(), indent=2, default=str)
        if path:
            with open(path, "w", encoding="utf-8") as fp:
                fp.write(payload)
        return payload

    def print_summary(self) -> None:
        print("=" * 80)
        print(f"ION_FLUX MODEL AUDIT SCORECARD: {self.model_name} (N={self.n_states} states, {self.n_params} params)")
        all_st = self._all_statuses()
        n_fail = sum(1 for s in all_st if s == "FAIL")
        n_warn = sum(1 for s in all_st if s == "WARN")
        n_pass = sum(1 for s in all_st if s == "PASS")
        print(f"OVERALL STATUS: {self.status} ({n_fail} FAIL, {n_warn} WARN, {n_pass} PASS)")
        print("=" * 80)

        # 1. Static & Compiler Integrity
        print("[1. STATIC & COMPILER INTEGRITY]")
        if self.static_audit:
            cpr_st = "PASS" if self.static_audit.get("cpr_jvp_probe_passed", False) else "WARN"
            cpr_diff = self.static_audit.get("cpr_jvp_probe_max_diff", 0.0)
            print(f"  [{cpr_st:<4}] CPR vs. Enzyme JVP        Max rel diff {cpr_diff:.1e} across random probes")

            ledger = self.static_audit.get("boundary_ledger", [])
            implicit_count = sum(len(e.get("implicit_zero_flux_faces", [])) for e in ledger)
            gauge_missing = [e["state"] for e in ledger if e.get("missing_gauge_anchor")]
            led_st = "WARN" if (implicit_count > 0 or gauge_missing) else "PASS"
            print(f"  [{led_st:<4}] Boundary Completeness     {implicit_count} faces use implicit zero-flux fallback")
            for e in ledger:
                for face in e.get("implicit_zero_flux_faces", []):
                    print(f"         - {e['state']}.{face}")
            if gauge_missing:
                print(f"         - Missing Dirichlet gauge anchor on spatial DAE: {', '.join(gauge_missing)}")
        else:
            print("  [SKIP] Static Audit            Compile with Engine(..., audit_compiler=True) for full checks")

        # 2. Initialization & Conditioning (t=0)
        print("\n[2. INITIALIZATION & CONDITIONING (t=0)]")
        if self.static_audit and "ic_health" in self.static_audit:
            ic = self.static_audit["ic_health"]
            ic_st = "PASS" if ic.get("ic_converged", False) else "FAIL"
            print(f"  [{ic_st:<4}] Algebraic Root Snap       Converged: {ic.get('ic_converged')}, iters: {ic.get('ic_iters')}")
            scaled_post = ic.get("ic_final_scaled_res")
            scaled_str = f" (row-scaled: {scaled_post:.1e})" if scaled_post is not None else ""
            print(f"         Pre-snap max res: {ic.get('pre_snap_alg_max_res', 0.0):.1e} -> Post-snap: {ic.get('ic_final_max_res', 0.0):.1e}{scaled_str}")
            if ic.get("max_snap_state"):
                print(f"         Max state delta: {ic.get('max_snap_state')} ({ic.get('max_snap_delta', 0.0):.3e})")
            j_max = ic.get("init_jac_max", 0.0)
            j_min = ic.get("init_jac_min", 0.0)
            cond_spread = (j_max / j_min) if (j_min > 0.0 and j_max > 0.0) else 0.0
            cond_st = "WARN" if cond_spread > 1e20 else "PASS"
            print(f"  [{cond_st:<4}] Jacobian Conditioning     Raw spread: {cond_spread:.1e} (row-equilibrated in LU)")
        else:
            print("  [SKIP] Initialization Audit    Compile with Engine(..., audit_compiler=True) for t=0 checks")

        # 3. Solver & Trajectory Integrity
        print("\n[3. SOLVER & TRAJECTORY INTEGRITY]")
        res_chk = self.checks.get("dae_residual", {})
        res_st = res_chk.get("status", "SKIP")
        if res_st != "SKIP":
            print(f"  [{res_st:<4}] Post-Hoc DAE Residual     Max ||F||_inf = {res_chk.get('max_residual', 0.0):.1e} (WRMS: {res_chk.get('max_wrms_residual', 0.0):.2f}, {res_chk.get('samples', 0)} steps sampled)")
            if res_chk.get("worst_state"):
                print(f"         Worst: {res_chk.get('worst_state')} at t={res_chk.get('worst_time', 0.0):.3f}s")
        else:
            print(f"  [SKIP] Post-Hoc DAE Residual     {res_chk.get('reason', 'N/A')}")

        sun_chk = self.checks.get("sundials_cross_check", {})
        sun_st = sun_chk.get("status", "SKIP")
        if sun_st in ("PASS", "WARN", "FAIL"):
            if "rmse_mv" in sun_chk:
                print(f"  [{sun_st:<4}] Native vs. SUNDIALS IDA   {sun_chk.get('target_var', 'V')} RMSE = {sun_chk.get('rmse_mv', 0.0):.3f} mV, Max = {sun_chk.get('max_diff_mv', 0.0):.3f} mV")
            elif "relative_l2_error" in sun_chk:
                print(f"  [{sun_st:<4}] Native vs. SUNDIALS IDA   Relative L2 error = {sun_chk.get('relative_l2_error', 0.0):.1e}")
            else:
                detail = sun_chk.get("note") or sun_chk.get("reason") or "Compared cleanly"
                print(f"  [{sun_st:<4}] Native vs. SUNDIALS IDA   {detail}")
        else:
            print(f"  [SKIP] Native vs. SUNDIALS IDA   {sun_chk.get('reason', 'N/A')}")

        guard_chk = self.checks.get("numerical_guardrails", {})
        guard_st = guard_chk.get("status", "SKIP")
        if guard_st in ("PASS", "WARN"):
            active = guard_chk.get("active_clamps", [])
            if active:
                print(f"  [{guard_st:<4}] Numerical Guardrails      {len(active)} clamp(s) saturated during trajectory:")
                for c in active:
                    lbl = c["label"]
                    dom = c["domain"]
                    pct = max(c.get("lo_hits_max_pct", 0.0), c.get("hi_hits_max_pct", 0.0))
                    tr = c.get("lo_t_range") or c.get("hi_t_range") or (0.0, 0.0)
                    print(f"         - {lbl} on {dom}: max {pct:.1f}% nodes, t=[{tr[0]:.1f}s .. {tr[1]:.1f}s]")
            else:
                print(f"  [{guard_st:<4}] Numerical Guardrails      0 clamps saturated")
        else:
            print(f"  [SKIP] Numerical Guardrails      {guard_chk.get('reason', 'N/A')}")

        step_chk = self.checks.get("step_health", {})
        step_st = step_chk.get("status", "PASS")
        tot = step_chk.get("total_steps", 0)
        rej = step_chk.get("rejected_steps", 0)
        frz = step_chk.get("realtime_frozen_steps", 0)
        min_dt = step_chk.get("min_dt")
        dt_str = f", min dt={min_dt:.1e}s" if min_dt is not None else ""
        print(f"  [{step_st:<4}] Step & Realtime Health    {tot} steps ({rej} rejected, {frz} frozen{dt_str})")
        for n in step_chk.get("notes", []):
            print(f"         {n}")

        # 4. Sensitivity & Protocols
        print("\n[4. SENSITIVITY & PROTOCOLS]")
        sens_chk = self.checks.get("parameter_sensitivity", {})
        sens_st = sens_chk.get("status", "SKIP")
        if sens_st in ("PASS", "WARN"):
            qoi = sens_chk.get("qoi_name", "QoI")
            top = sens_chk.get("sens_ranking", [])[:3]
            top_str = ", ".join(f"{name} ({s:.1e})" for name, s, _ in top)
            print(f"  [{sens_st:<4}] Parameter Coverage        QoI: {qoi} | Top: {top_str}")
            for w in sens_chk.get("warnings", []):
                print(f"         {w}")
        else:
            print(f"  [SKIP] Parameter Coverage        {sens_chk.get('error', 'N/A')}")

        trans_chk = self.checks.get("sequence_transitions", {})
        trans_st = trans_chk.get("status", "SKIP")
        if trans_st != "SKIP":
            tr_list = trans_chk.get("transitions", [])
            print(f"  [{trans_st:<4}] Protocol Transitions      {len(tr_list)} transition(s) recorded cleanly")
            for tr in tr_list:
                print(f"         Step {tr['step_idx']}: {tr['termination_reason']} at t={tr['trigger_t']:.3f}s (width={tr['bisection_width']:.1e})")
        else:
            print(f"  [SKIP] Protocol Transitions      {trans_chk.get('reason', 'N/A')}")

        print("-" * 80)
        print("Drill-down: .show_math() | .show_compute() | .show_boundaries() | .show_clamps() | .show_residuals() | .show_sensitivities() | .to_json()")
        print("=" * 80 + "\n")

    def show_compute(self, state: Optional[str] = None) -> None:
        pretty = self.static_audit.get("compute_pretty")
        if not pretty:
            print("Compute IR unavailable. Compile Engine with `audit_compiler=True`.")
            return
        if not state:
            print(pretty)
            return
        sections = pretty.split("// === Eq: ")
        matched = [sections[0]] if state in sections[0] else []
        for sec in sections[1:]:
            if sec.startswith(f"{state} "):
                matched.append("// === Eq: " + sec)
        print("\n".join(matched) if matched else f"No Compute IR section found for '{state}'.")

    def show_residuals(self, n: int = 5) -> None:
        chk = self.checks.get("dae_residual", {})
        top = chk.get("top_offenders", [])
        if not top:
            print("No post-hoc residual samples recorded.")
            return
        print(f"Top {min(n, len(top))} Worst Residual Samples:")
        print(f"{'Time [s]':<12} | {'State':<24} | {'|Residual|':<12} | {'WRMS':<10}")
        print("-" * 66)
        for item in top[:n]:
            print(f"{item['time']:<12.4f} | {item['state']:<24} | {item['residual']:<12.3e} | {item['wrms']:<10.3f}")

    def show_sensitivities(self) -> None:
        chk = self.checks.get("parameter_sensitivity", {})
        ranking = chk.get("sens_ranking", [])
        if not ranking:
            print("No parameter sensitivity data recorded.")
            return
        print(f"Parameter Sensitivity Ranking (QoI: {chk.get('qoi_name', 'QoI')}):")
        print(f"{'Parameter':<20} | {'Normalized Sens':<16} | {'Raw d(QoI)/dp':<16}")
        print("-" * 58)
        for p_name, norm_s, raw_g in ranking:
            print(f"{p_name:<20} | {norm_s:<16.4e} | {raw_g:<16.4e}")

    def show_clamps(self) -> None:
        chk = self.checks.get("numerical_guardrails", {})
        active = chk.get("active_clamps", [])
        if not active:
            print("No clamp saturation recorded.")
            return
        for c in active:
            print(f"Clamp: {c['label']} (state={c['state']}, domain={c['domain']})")
            if c.get("lo_hits_max_pct", 0) > 0:
                print(f"  Lower bound hit: max {c['lo_hits_max_pct']:.1f}% nodes, t range={c['lo_t_range']}")
            if c.get("hi_hits_max_pct", 0) > 0:
                print(f"  Upper bound hit: max {c['hi_hits_max_pct']:.1f}% nodes, t range={c['hi_t_range']}")

    def show_transitions(self) -> None:
        trans = self.checks.get("sequence_transitions", {}).get("transitions", [])
        if not trans:
            print("No protocol sequence transitions recorded.")
            return
        for tr in trans:
            print(f"Step {tr['step_idx']}: {tr['termination_reason']} at t={tr['trigger_t']:.4f}s | bisection_width={tr['bisection_width']:.2e} | trigger_res={tr['trigger_residual']:.2e}")

    def show_math(self, state: Optional[str] = None) -> None:
        pretty = self.static_audit.get("math_pretty")
        if not pretty:
            print("Math IR unavailable. Compile Engine with `audit_compiler=True`.")
            return
        if state:
            lines = [l for l in pretty.splitlines() if state in l or l.startswith("===") or l.startswith("Shared")]
            print("\n".join(lines))
        else:
            print(pretty)

    def show_boundaries(self) -> None:
        ledger = self.static_audit.get("boundary_ledger", [])
        if not ledger:
            print("Boundary ledger unavailable. Compile Engine with `audit_compiler=True`.")
            return
        print(f"{'State':<16} | {'Domain':<12} | {'Kind':<8} | {'Faces & Stitching'}")
        print("-" * 75)
        for e in ledger:
            kind = "DAE" if e.get("is_dae") else "PDE"
            faces_str = ", ".join(f"{f}={t}" for f, t in e.get("faces", {}).items())
            print(f"{e['state']:<16} | {e['domain']:<12} | {kind:<8} | {faces_str}")


def run_solver_audit(
    engine: Any,
    result: Any,
    parameters: Dict[str, float],
    protocol: Any,
    t_span: tuple,
    t_eval: Optional[np.ndarray],
    rel_tol: Optional[float],
    abs_tol: Optional[float],
) -> SolverAuditReport:
    """Executes all runtime post-hoc verification passes and builds the SolverAuditReport."""
    payload = collect_solver_audit_checks(
        engine=engine,
        result=result,
        parameters=parameters,
        protocol=protocol,
        t_span=t_span,
        t_eval=t_eval,
        rel_tol=rel_tol,
        abs_tol=abs_tol,
    )
    return SolverAuditReport(**payload)


AuditReport = SolverAuditReport


class AuditSession:
    """
    Context manager orchestrating scoped compile-time and solve-time model audits:
        with fx.audit() as audit:
            engine = fx.Engine(model=MyModel())
            res = engine.solve(protocol=protocol)
        audit.print_summary()
        assert audit.passed
    """

    def __init__(
        self,
        compiler: bool = True,
        solver: bool = True,
        rel_tol: Optional[float] = None,
        abs_tol: Optional[float] = None,
    ):
        self.compiler = compiler
        self.solver = solver
        self.rel_tol = rel_tol
        self.abs_tol = abs_tol
        self._token: Optional[contextvars.Token] = None
        self.static_reports: List[Dict[str, Any]] = []
        self.reports: List[SolverAuditReport] = []

    def __enter__(self) -> "AuditSession":
        self._token = _AUDIT_CONTEXT.set(self)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._token is not None:
            _AUDIT_CONTEXT.reset(self._token)
            self._token = None

    def record_static(self, static_report: Dict[str, Any]) -> None:
        self.static_reports.append(static_report)

    def record_solver(self, solver_report: SolverAuditReport) -> None:
        self.reports.append(solver_report)

    @property
    def report(self) -> Optional[SolverAuditReport]:
        return self.reports[-1] if self.reports else None

    @property
    def checks(self) -> Dict[str, Any]:
        return self.reports[-1].checks if self.reports else {}

    @property
    def provenance(self) -> Dict[str, Any]:
        return self.reports[-1].provenance if self.reports else {}

    @property
    def passed(self) -> bool:
        return self.status != "FAIL"

    @property
    def status(self) -> str:
        if not self.reports and not self.static_reports:
            return "EMPTY"
        statuses: List[str] = []
        for r in self.reports:
            statuses.extend(r._all_statuses())
        for s in self.static_reports:
            statuses.extend(grade_audit({}, s))
        return reduce_status(statuses)

    def __bool__(self) -> bool:
        return True

    def __len__(self) -> int:
        return len(self.reports)

    def __getitem__(self, idx: int) -> SolverAuditReport:
        return self.reports[idx]

    def to_dict(self) -> Dict[str, Any]:
        if len(self.reports) == 1 and len(self.static_reports) <= 1:
            return self.reports[0].to_dict()
        return {
            "status": self.status,
            "passed": self.passed,
            "n_runs": len(self.reports),
            "runs": [r.to_dict() for r in self.reports],
            "static_audits": self.static_reports if not self.reports else [],
        }

    def to_json(self, path: Optional[str] = None) -> str:
        payload = json.dumps(self.to_dict(), indent=2, default=str)
        if path:
            with open(path, "w", encoding="utf-8") as fp:
                fp.write(payload)
        return payload

    def print_summary(self) -> None:
        if self.reports:
            for r in self.reports:
                r.print_summary()
            return
        if self.static_reports:
            for s in self.static_reports:
                stub = SolverAuditReport(
                    model_name="StaticOnly",
                    n_states=0,
                    n_params=0,
                    checks={"dae_residual": {"status": "SKIP", "reason": "No solve() executed inside fx.audit()"}},
                    static_audit=s,
                )
                stub.print_summary()
            return
        print("AuditSession: no Engine compilation or solve() calls captured.")

    def _require_report(self) -> SolverAuditReport:
        if not self.reports:
            raise RuntimeError("No solve() report captured in this AuditSession.")
        return self.reports[-1]

    def show_clamps(self) -> None:
        self._require_report().show_clamps()

    def show_transitions(self) -> None:
        self._require_report().show_transitions()

    def show_residuals(self, n: int = 5) -> None:
        self._require_report().show_residuals(n=n)

    def show_sensitivities(self) -> None:
        self._require_report().show_sensitivities()

    def show_math(self, state: Optional[str] = None) -> None:
        if self.reports:
            self.reports[-1].show_math(state=state)
        elif self.static_reports:
            print(self.static_reports[-1].get("math_pretty", "Math IR unavailable."))
        else:
            print("No audit data captured.")

    def show_compute(self, state: Optional[str] = None) -> None:
        if self.reports:
            self.reports[-1].show_compute(state=state)
        elif self.static_reports:
            print(self.static_reports[-1].get("compute_pretty", "Compute IR unavailable."))
        else:
            print("No audit data captured.")

    def show_boundaries(self) -> None:
        if self.reports:
            self.reports[-1].show_boundaries()
        elif self.static_reports:
            stub = SolverAuditReport("StaticOnly", 0, 0, {}, static_audit=self.static_reports[-1])
            stub.show_boundaries()
        else:
            print("No audit data captured.")


def audit(
    compiler: bool = True,
    solver: bool = True,
    rel_tol: Optional[float] = None,
    abs_tol: Optional[float] = None,
) -> AuditSession:
    """
    Creates a scoped model-auditing context manager.

    Usage:
        with fx.audit() as report:
            engine = fx.Engine(model=MyModel())
            res = engine.solve(protocol=protocol)
        report.print_summary()
        assert report.passed
    """
    return AuditSession(compiler=compiler, solver=solver, rel_tol=rel_tol, abs_tol=abs_tol)