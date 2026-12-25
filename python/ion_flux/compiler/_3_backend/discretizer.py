"""
Finite Volume Method (FVM) Discretizer.

Transforms continuum N-Dimensional Math IR (MathSystem) into 1D loop-level
Compute IR statements suitable for Ahead-Of-Time (AOT) C++ code generation.

Architecture Overview:
  ┌─────────────────────────────────────────────────────────────────────────┐
  │                           FVMDiscretizer                                │
  │   Orchestrates equation loops, Dirichlet overrides, and diagnostics     │
  └───────┬──────────────┬──────────────┬──────────────┬──────────────┬─────┘
          │              │              │              │              │
          ▼              ▼              ▼              ▼              ▼
   ┌─────────────┐┌─────────────┐┌─────────────┐┌─────────────┐┌─────────────┐
   │ MeshMetrics ││StateSampler ││  Spatial    ││  Piecewise  ││     ALE     │
   │  C-array    ││Face inter-  ││  Stencils   ││   Stitcher  ││ Kinematics  │
   │  geometry   ││polation & BC││ Grad & Div  ││Harmonic flux││Grid dilation│
   └─────────────┘└─────────────┘└─────────────┘└─────────────┘└─────────────┘
"""

from typing import Dict, Any, Optional, List, Tuple
from ion_flux.compiler._2_middle_end.topology import TopologyAnalyzer
from ion_flux.compiler._2_middle_end.semantics import SemanticContext
from ion_flux.compiler._3_backend.compute_ir import (
    Expr, Stmt, Literal, Var, ArrayAccess, BinaryOp, FuncCall, Ternary,
    UnaryMinus, VarDecl, Loop, Assign, Comment,
)
from ion_flux.compiler._3_backend.math_ir import (
    MathExpr, MathScalar, MathParameter, MathState, MathBinaryOp,
    MathUnaryOp, MathClamp, MathGrad, MathDiv, MathDt, MathCoords, MathIntegral,
    MathBoundaryRef, MathEquation, MathObservable, MathDirichletOverride,
    MathInitialCondition, MathSystem, extract_domain_name,
)
from ion_flux.compiler._3_backend.discretizer_indexing import (
    resolve_axis, _simplify_idx_expr, _eval_idx_bounds, IndexManager, MeshMetrics,
)
from ion_flux.compiler._3_backend.discretizer_stencils import (
    StateSampler, PiecewiseFluxStitcher, SpatialStencils, AleKinematics, IntegralQuadrature,
)
from ion_flux.compiler._3_backend.discretizer_cse import (
    hoist_cse_and_reductions, deduplicate_top_level_reductions,
)


# =============================================================================
# Primary FVM Discretizer Coordinator
# =============================================================================

class FVMDiscretizer:
    """
    Central compiler pass coordinating the discretization of Math IR into Compute IR.
    Delegates spatial stencils, state sampling, flux stitching, and ALE kinematics
    to specialized sub-components.
    """

    _BINARY_OPERATORS = {
        "add": "+", "sub": "-", "mul": "*", "div": "/", "pow": "std::pow",
        "gt": ">", "lt": "<", "ge": ">=", "le": "<=", "eq": "==", "ne": "!="
    }

    _UNARY_OPERATORS = {
        "abs": "std::abs", "exp": "std::exp", "log": "std::log",
        "sin": "std::sin", "cos": "std::cos", "sqrt": "std::sqrt"
    }

    def __init__(
        self,
        layout: Any,
        topo: TopologyAnalyzer,
        semantic_ctx: Optional[SemanticContext] = None,
        state_map: Optional[Dict[str, Any]] = None,
        target: str = "cpu",
        math_sys: Optional[MathSystem] = None
    ):
        self.layout = layout
        self.topo = topo
        self.semantic_ctx = semantic_ctx
        self.state_map = state_map or {}
        self.target = target
        self.audit_compiler = False
        self._clamp_watchpoints: Dict[tuple, Dict[str, Any]] = {}
        self._cse_counter = 0
        self._stmt_sink: Optional[List[Stmt]] = None

        self.neumann_bcs = math_sys.neumann_bcs if math_sys else {}
        self.dirichlet_bcs = math_sys.dirichlet_bcs if math_sys else {}
        self.dynamic_domain_bindings = math_sys.dynamic_domain_bindings if math_sys else {}

        # Initialize modular subsystems
        self.metrics = MeshMetrics(layout, topo, self.dynamic_domain_bindings)
        self.sampler = StateSampler(layout, topo, self.dirichlet_bcs)
        self.stitcher = PiecewiseFluxStitcher(topo, layout)
        self.stencils = SpatialStencils(self.metrics, self.stitcher, topo, layout, self.neumann_bcs, discretizer=self)
        self.ale = AleKinematics(self.dynamic_domain_bindings, self.state_map, layout)
        self.quadrature = IntegralQuadrature(self.metrics, topo, layout, discretizer=self)

    def _next_cse_id(self) -> int:
        idx = self._cse_counter
        self._cse_counter += 1
        return idx

    def _bind_math_system(self, math_sys: MathSystem) -> None:
        self.neumann_bcs = math_sys.neumann_bcs
        self.dirichlet_bcs = math_sys.dirichlet_bcs
        self.dynamic_domain_bindings = math_sys.dynamic_domain_bindings
        self.metrics.dynamic_domains = self.dynamic_domain_bindings
        self.sampler.dirichlet_bcs = self.dirichlet_bcs
        self.stencils.neumann_bcs = self.neumann_bcs
        self.ale.dynamic_domain_bindings = self.dynamic_domain_bindings

    # -------------------------------------------------------------------------
    # Top-Level Entry Points
    # -------------------------------------------------------------------------

    def discretize_system(self, math_sys: MathSystem, audit_compiler: bool = False) -> Tuple[List[Stmt], List[Stmt], List[Stmt]]:
        """
        Translates a complete MathSystem into C++ Compute IR statement blocks.

        Returns:
            Tuple of (l_phys_stmts, equation_stmts, observable_stmts).
        """
        self.audit_compiler = audit_compiler
        self._clamp_watchpoints = {}
        self._cse_counter = 0
        self._bind_math_system(math_sys)
        l_phys_stmts = self._generate_physical_length_constants(math_sys)

        eq_stmts: List[Stmt] = []
        for eq in math_sys.equations:
            eq_stmts.extend(self.discretize_equation(eq))

        for override in math_sys.dirichlet_overrides:
            eq_stmts.extend(self.discretize_dirichlet_override(override))

        eq_stmts = deduplicate_top_level_reductions(eq_stmts)

        obs_stmts: List[Stmt] = []
        for obs in math_sys.observables:
            obs_stmts.extend(self.discretize_observable(obs))

        obs_stmts = deduplicate_top_level_reductions(obs_stmts)

        return l_phys_stmts, eq_stmts, obs_stmts

    def discretize_audit_observables(self) -> Tuple[List[Stmt], List[Dict[str, Any]]]:
        """Emits scalar lower/upper clamp saturation fraction observables into audit_obs[]."""
        if not self.audit_compiler or not self._clamp_watchpoints:
            return [], []

        stmts: List[Stmt] = []
        meta: List[Dict[str, Any]] = []
        for k, (_, wp) in enumerate(self._clamp_watchpoints.items()):
            target_domain = wp["target_domain"]
            bounds_override = wp["bounds_override"]
            axes = self.topo.get_axes(target_domain)
            base_axis = resolve_axis(self.topo, axes[-1]) if axes else None
            idx_mgr = self._build_index_manager(axes, bounds_override)

            raw_ir = self.lower_expr(wp["child"], idx_mgr, current_axis=base_axis)
            lo_ir = self.lower_expr(wp["lower"], idx_mgr, current_axis=base_axis)
            hi_ir = self.lower_expr(wp["upper"], idx_mgr, current_axis=base_axis)

            raw_var = f"_cl_raw_{k}"
            lo_var = f"_cl_lo_{k}"
            hi_var = f"_cl_hi_{k}"
            cnt_lo = f"_cl_hits_lo_{k}"
            cnt_hi = f"_cl_hits_hi_{k}"

            total_nodes = 1
            for ax in axes:
                b_ax = self.topo.get_base_axis(ax)
                res = self.topo.domains.get(ax, {}).get("resolution", 1)
                _, loop_res = bounds_override.get(b_ax, (0, res))
                total_nodes *= max(loop_res, 1)

            stmts.append(Comment(f"Clamp Watchpoint [{k}]: {wp['label']} ({wp['state_name']})", is_section=True))
            stmts.append(VarDecl("int", cnt_lo, Literal(0)))
            stmts.append(VarDecl("int", cnt_hi, Literal(0)))

            body: List[Stmt] = [
                VarDecl("const double", raw_var, raw_ir),
                VarDecl("const double", lo_var, lo_ir),
                VarDecl("const double", hi_var, hi_ir),
                Assign(Var(cnt_lo), BinaryOp("+", Var(cnt_lo), Ternary(BinaryOp("<", Var(raw_var), Var(lo_var)), Literal(1), Literal(0)))),
                Assign(Var(cnt_hi), BinaryOp("+", Var(cnt_hi), Ternary(BinaryOp(">", Var(raw_var), Var(hi_var)), Literal(1), Literal(0)))),
            ]
            stmts.extend(self._wrap_in_loop_nest(body, axes, bounds_override))
            stmts.append(Assign(ArrayAccess("audit_obs", Literal(2 * k)), BinaryOp("/", Var(f"(double){cnt_lo}"), Literal(float(total_nodes)))))
            stmts.append(Assign(ArrayAccess("audit_obs", Literal(2 * k + 1)), BinaryOp("/", Var(f"(double){cnt_hi}"), Literal(float(total_nodes)))))

            meta.append({
                "index": k,
                "lower_slot": 2 * k,
                "upper_slot": 2 * k + 1,
                "label": wp["label"],
                "state": wp["state_name"],
                "domain": wp["region_name"] or target_domain or "0D",
                "total_nodes": total_nodes,
            })

        return stmts, meta

    def discretize_initial_conditions(self, math_sys: MathSystem) -> Tuple[List[Stmt], List[Stmt]]:
        """Lowers initial conditions into 1D Compute IR assignments to y0[]."""
        self._bind_math_system(math_sys)
        l_phys_ic_stmts = self._generate_physical_length_constants(math_sys, include_dynamic=False)
        ic_stmts: List[Stmt] = []
        for ic in math_sys.initial_conditions:
            ic_stmts.extend(self._discretize_single_ic(ic))
        return l_phys_ic_stmts, ic_stmts

    def _discretize_single_ic(self, ic: MathInitialCondition) -> List[Stmt]:
        axes = self.topo.get_axes(ic.target_domain)
        base_axis = resolve_axis(self.topo, axes[-1]) if axes else None
        idx_mgr = self._build_index_manager(axes, {})

        offset = self.layout.state_offsets[ic.state_name][0]
        flat_idx = idx_mgr.get_flat_index(ic.target_domain)
        idx_expr = Literal(offset) if not ic.target_domain else BinaryOp("+", Literal(offset), flat_idx)
        y0_access = ArrayAccess("y0", idx_expr, symbol=ic.state_name, base_offset=offset)
        sink: List[Stmt] = []
        self._stmt_sink = sink
        try:
            rhs_expr = self.lower_expr(ic.expr, idx_mgr, current_axis=base_axis)
        finally:
            self._stmt_sink = None

        body = sink + hoist_cse_and_reductions(Assign(y0_access, rhs_expr), self._next_cse_id)
        return [Comment(f"IC: {ic.state_name}")] + self._wrap_in_loop_nest(body, axes, {})

    def discretize_equation(self, eq: MathEquation) -> List[Stmt]:
        """Lowers an implicit MathEquation into a nested coordinate loop assigning to res[]."""
        axes = self.topo.get_axes(eq.target_domain)
        bounds_override = eq.bounds_override or {}
        base_axis = resolve_axis(self.topo, axes[-1]) if axes else None

        idx_mgr = self._build_index_manager(axes, bounds_override)

        offset = self.layout.state_offsets[eq.state_name][0]
        flat_idx = idx_mgr.get_flat_index(eq.target_domain)
        idx_expr = Literal(offset) if not eq.target_domain else BinaryOp("+", Literal(offset), flat_idx)
        res_access = ArrayAccess("res", idx_expr, symbol=eq.state_name, base_offset=offset)

        self._active_eq_ctx = {
            "state_name": eq.state_name,
            "target_domain": eq.target_domain,
            "bounds_override": bounds_override,
            "region_name": eq.current_region.domain_name if (eq.is_piecewise and eq.current_region) else None,
        }

        sink: List[Stmt] = []
        self._stmt_sink = sink
        try:
            lhs_expr = self.lower_expr(eq.lhs, idx_mgr, current_axis=base_axis, current_eq=eq)
            rhs_expr = self.lower_expr(eq.rhs, idx_mgr, current_axis=base_axis, current_eq=eq)

            # Inject ALE grid velocity dilution terms if domain boundary is dynamic
            for ale_term in self.ale.generate_dilution_terms(
                eq.state_name, idx_mgr, base_axis, self.lower_expr
            ):
                rhs_expr = BinaryOp("+", rhs_expr, ale_term)
        finally:
            self._stmt_sink = None
            self._active_eq_ctx = None

        # Implicit residual convention: res = lhs - rhs (drop redundant - 0.0)
        if isinstance(rhs_expr, Literal) and float(rhs_expr.val) == 0.0:
            res_expr = lhs_expr
        else:
            res_expr = BinaryOp("-", lhs_expr, rhs_expr)
        assignment = Assign(res_access, res_expr)
        body = sink + hoist_cse_and_reductions(assignment, self._next_cse_id)
        reg_tag = f", region={eq.current_region.domain_name}" if (eq.is_piecewise and eq.current_region) else ""
        header = Comment(f"Eq: {eq.state_name} (domain={eq.target_domain or '0D'}{reg_tag})", is_section=True)
        return [header] + self._wrap_in_loop_nest(body, axes, bounds_override)

    def discretize_dirichlet_override(self, override: MathDirichletOverride) -> List[Stmt]:
        """Directly enforces Dirichlet state constraints: res[boundary_idx] = y - y_boundary."""
        state_obj = self.state_map.get(override.state_name)
        domain = getattr(state_obj, "domain", None)
        target_domain_name = domain.name if domain else None
        last_axis = self.topo.get_axes(target_domain_name)[-1] if target_domain_name else None
        base_axis = resolve_axis(self.topo, last_axis) if last_axis else None

        if last_axis:
            res = self.topo.domains.get(last_axis, {}).get("resolution", 1)
            start = self.topo.domains.get(last_axis, {}).get("start_idx", 0)
        else:
            res = 1
            start = 0

        target_idx = start if override.side == "left" else start + res - 1

        idx_mgr = IndexManager(self.topo)
        if base_axis:
            idx_mgr.register(base_axis, Literal(target_idx))

        offset = self.layout.state_offsets[override.state_name][0]
        flat_idx = idx_mgr.get_flat_index(target_domain_name)

        idx_expr = Literal(offset) if not target_domain_name else BinaryOp("+", Literal(offset), flat_idx)
        res_access = ArrayAccess("res", idx_expr, symbol=override.state_name, base_offset=offset)
        y_access = ArrayAccess("y", idx_expr, symbol=override.state_name, base_offset=offset)
        sink: List[Stmt] = []
        self._stmt_sink = sink
        try:
            rhs_expr = self.lower_expr(override.value_expr, idx_mgr, current_axis=base_axis)
        finally:
            self._stmt_sink = None

        return [
            Comment(f"Dirichlet BC: {override.state_name}.{override.side}"),
            *sink,
            Assign(res_access, BinaryOp("-", y_access, rhs_expr)),
        ]

    def discretize_observable(self, obs: MathObservable) -> List[Stmt]:
        """Lowers an observable diagnostic metric into an assignment to obs[]."""
        axes = self.topo.get_axes(obs.target_domain)
        bounds_override = obs.bounds_override or {}
        base_axis = resolve_axis(self.topo, axes[-1]) if axes else None

        idx_mgr = self._build_index_manager(axes, bounds_override)

        offset = self.layout.obs_offsets[obs.name][0]
        flat_idx = idx_mgr.get_flat_index(obs.target_domain)
        idx_expr = Literal(offset) if not obs.target_domain else BinaryOp("+", Literal(offset), flat_idx)
        obs_access = ArrayAccess("obs", idx_expr, symbol=obs.name, base_offset=offset)

        sink: List[Stmt] = []
        self._stmt_sink = sink
        try:
            rhs_expr = self.lower_expr(obs.expr, idx_mgr, current_axis=base_axis)
        finally:
            self._stmt_sink = None

        assignment = Assign(obs_access, rhs_expr)
        body = sink + hoist_cse_and_reductions(assignment, self._next_cse_id)

        return [Comment(f"Obs: {obs.name}", is_section=True)] + self._wrap_in_loop_nest(body, axes, bounds_override)

    # -------------------------------------------------------------------------
    # Expression Translation Pipeline
    # -------------------------------------------------------------------------

    def lower_expr(
        self,
        node: MathExpr,
        idx_mgr: IndexManager,
        current_axis: Optional[str] = None,
        face: Optional[str] = None,
        current_eq: Optional[MathEquation] = None
    ) -> Expr:
        """Translates a typed MathExpr into Compute IR, intercepting Neumann boundary tags."""
        if face and getattr(node, "bc_id", None):
            bc_info = self.neumann_bcs.get(node.bc_id, {}).get(face)
            if bc_info is not None:
                axis = resolve_axis(self.topo, bc_info.domain) or current_axis
                res = self.topo.domains.get(axis, {}).get("resolution", 1)
                start = self.topo.domains.get(axis, {}).get("start_idx", 0)
                base_axis = self.topo.get_base_axis(axis)

                edge_idx = start if face == "left" else start + res - 1
                cond = self._simplify_eq_cond(idx_mgr.get_local(base_axis), edge_idx, idx_mgr.var_bounds)
                if cond is False:
                    return self._dispatch(node, idx_mgr, current_axis, face, current_eq)
                bc_ir = self.lower_expr(bc_info.expr, idx_mgr, current_axis, face=None, current_eq=current_eq)
                if cond is True:
                    return bc_ir
                else_mgr = _narrow_else_bounds(idx_mgr, cond)
                return Ternary(cond, bc_ir, self._dispatch(node, else_mgr, current_axis, face, current_eq))

        return self._dispatch(node, idx_mgr, current_axis, face, current_eq)

    def _simplify_eq_cond(
        self,
        idx_expr: Expr,
        target_val: int,
        var_bounds: Optional[Dict[str, Tuple[int, int]]],
    ) -> Any:
        idx_s = _simplify_idx_expr(idx_expr)
        b = _eval_idx_bounds(idx_s, var_bounds)
        if b is not None:
            if target_val < b[0] or target_val > b[1]:
                return False
            if b[0] == b[1] == target_val:
                return True
        return BinaryOp("==", idx_s, Literal(target_val))

    def _dispatch(
        self,
        node: MathExpr,
        idx_mgr: IndexManager,
        current_axis: Optional[str],
        face: Optional[str],
        current_eq: Optional[MathEquation]
    ) -> Expr:
        """Pattern matches typed Math IR expressions to their discrete Compute IR nodes."""
        match node:
            case MathScalar(value=value):
                return Literal(value)

            case MathParameter(name=p_name, offset=offset):
                return ArrayAccess("p", Literal(offset), symbol=p_name, base_offset=offset)

            case MathState():
                if face and current_axis:
                    return self.sampler.sample_face(
                        node, idx_mgr, face, current_axis, self.lower_expr
                    )
                return self.sampler.sample_cell(node, idx_mgr)

            case MathBoundaryRef():
                return self._lower_boundary_ref(node, idx_mgr, current_axis)

            case MathBinaryOp(op=op, left=left, right=right):
                lhs_ir = self.lower_expr(left, idx_mgr, current_axis, face, current_eq)
                rhs_ir = self.lower_expr(right, idx_mgr, current_axis, face, current_eq)

                if op in ("max", "min"):
                    return FuncCall(f"std::{op}", [lhs_ir, rhs_ir])

                bin_op = (
                    BinaryOp(self._BINARY_OPERATORS[op], lhs_ir, rhs_ir)
                    if op != "pow" else
                    FuncCall("std::pow", [lhs_ir, rhs_ir])
                )

                if op in ("gt", "lt", "ge", "le", "eq", "ne"):
                    return Ternary(bin_op, Literal(1.0), Literal(0.0))
                return bin_op

            case MathUnaryOp(op="neg", child=child):
                child_ir = self.lower_expr(child, idx_mgr, current_axis, face, current_eq)
                return UnaryMinus(child_ir)

            case MathClamp(child=child, lower=lower, upper=upper, label=lbl):
                if self.audit_compiler and getattr(self, "_active_eq_ctx", None):
                    ctx = self._active_eq_ctx
                    reg_key = ctx["region_name"] or ctx["target_domain"] or "0D"
                    wp_key = (lbl or f"clamp_{len(self._clamp_watchpoints)}", reg_key, id(child))
                    if wp_key not in self._clamp_watchpoints:
                        self._clamp_watchpoints[wp_key] = {
                            "label": lbl or f"clamp_{len(self._clamp_watchpoints)}",
                            "state_name": ctx["state_name"],
                            "target_domain": ctx["target_domain"],
                            "bounds_override": ctx["bounds_override"],
                            "region_name": ctx["region_name"],
                            "child": child,
                            "lower": lower,
                            "upper": upper,
                        }
                c_ir = self.lower_expr(child, idx_mgr, current_axis, face, current_eq)
                lo_ir = self.lower_expr(lower, idx_mgr, current_axis, face, current_eq)
                hi_ir = self.lower_expr(upper, idx_mgr, current_axis, face, current_eq)
                return FuncCall("std::min", [FuncCall("std::max", [c_ir, lo_ir]), hi_ir])

            case MathUnaryOp(op=op, child=child):
                child_ir = self.lower_expr(child, idx_mgr, current_axis, face, current_eq)
                func_name = self._UNARY_OPERATORS.get(op, op)
                return FuncCall(func_name, [child_ir])

            case MathDt(child=MathState() as state):
                return self.sampler.sample_cell(state, idx_mgr, force_ydot=True)

            case MathDt(child=child):
                return self.lower_expr(child, idx_mgr, current_axis, face, current_eq)

            case MathCoords(axis=axis):
                base_axis = resolve_axis(self.topo, axis or current_axis)
                if not base_axis or self.topo.domains.get(base_axis, {}).get("coord_sys") == "unstructured":
                    return Literal(0.0)
                return self.metrics.cell_coordinate(base_axis, idx_mgr.get_local(base_axis))

            case MathGrad(child=child, axis=axis):
                return self.stencils.gradient(
                    child, axis or current_axis, idx_mgr, face, current_eq, self.lower_expr
                )

            case MathDiv(child=child, axis=axis):
                return self.stencils.divergence(
                    child, axis or current_axis, idx_mgr, current_eq, self.lower_expr
                )

            case MathIntegral(child=child, over_domain=over_domain):
                return self.quadrature.lower_integral(
                    child, over_domain, idx_mgr, self.lower_expr
                )

            case _:
                return Literal(0.0)

    # -------------------------------------------------------------------------
    # Private Helpers & Legacy AST Dict Fallback
    # -------------------------------------------------------------------------

    def _lower_boundary_ref(
        self,
        node: MathBoundaryRef,
        idx_mgr: IndexManager,
        current_axis: Optional[str]
    ) -> Expr:
        """Evaluates an expression pinned to a domain boundary face."""
        cloned_idx_mgr = idx_mgr.clone()
        domain_name = node.domain or extract_domain_name(node.child)

        if domain_name:
            base_axis = resolve_axis(self.topo, domain_name)
            start = self.topo.domains.get(base_axis, {}).get("start_idx", 0)
            res = self.topo.domains.get(base_axis, {}).get("resolution", 1)
            pinned_idx = start if node.side == "left" else start + res - 1
            cloned_idx_mgr.register(base_axis, Literal(pinned_idx))

        return self.lower_expr(node.child, cloned_idx_mgr, current_axis=domain_name or current_axis)

    def _generate_physical_length_constants(self, math_sys: MathSystem, include_dynamic: bool = True) -> List[Stmt]:
        """Declares local C++ physical domain lengths (L_phys_*), handling dynamic ALE moving boundaries."""
        l_phys_stmts: List[Stmt] = [VarDecl("double", "L_phys_default", Literal(1.0))]

        for domain_name, domain_info in self.topo.domains.items():
            if domain_info.get("type") == "composite":
                continue

            if include_dynamic and domain_name in math_sys.dynamic_domain_bindings:
                binding = math_sys.dynamic_domain_bindings[domain_name]
                idx_mgr = IndexManager(self.topo)
                idx_mgr.register(self.topo.get_base_axis(domain_name), Literal(0))
                rhs_ir = self.lower_expr(binding["rhs_expr"], idx_mgr, current_axis=domain_name)
                l_phys_stmts.append(
                    VarDecl("double", f"L_phys_{domain_name}", FuncCall("std::max", [Literal("1e-12"), rhs_ir]))
                )
            else:
                bounds = domain_info.get("bounds", (0.0, 1.0))
                l_phys_stmts.append(
                    VarDecl("double", f"L_phys_{domain_name}", Literal(float(bounds[1] - bounds[0])))
                )

        return l_phys_stmts

    def _build_index_manager(self, axes: List[str], bounds_override: Dict[str, tuple]) -> IndexManager:
        """Instantiates an IndexManager pre-registered with active coordinate loop variables."""
        idx_mgr = IndexManager(self.topo)
        for axis in axes:
            base_axis = self.topo.get_base_axis(axis)
            start_idx = self.topo.domains.get(axis, {}).get("start_idx", 0)
            res = self.topo.domains.get(axis, {}).get("resolution", 1)
            loop_start, loop_res = bounds_override.get(base_axis, (start_idx, res))
            loop_var = f"idx_{axis}"
            idx_mgr.var_bounds[loop_var] = (0, max(loop_res - 1, 0))
            idx_expr = Var(loop_var) if loop_start == 0 else BinaryOp("+", Var(loop_var), Literal(loop_start))
            idx_mgr.register(base_axis, idx_expr)
        return idx_mgr

    def _wrap_in_loop_nest(
        self,
        body: List[Stmt],
        axes: List[str],
        bounds_override: Dict[str, tuple]
    ) -> List[Stmt]:
        """Wraps Compute IR statements in nested coordinate loops, injecting OpenMP pragmas if targeted."""
        current_body = body
        for i, axis in reversed(list(enumerate(axes))):
            base_axis = self.topo.get_base_axis(axis)
            res = self.topo.domains.get(axis, {}).get("resolution", 1)
            _, loop_res = bounds_override.get(base_axis, (0, res))
            loop_var = f"idx_{axis}"
            pragma = "#pragma omp parallel for" if i == 0 and loop_res > 50 and "omp" in self.target else ""
            current_body = [Loop(loop_var, Literal(0), Literal(loop_res), current_body, pragma)]
        return current_body
