"""
Finite-volume spatial stencils, state sampling, piecewise harmonic flux
stitching, ALE grid kinematics, and integral quadrature lowering.
"""

from typing import Dict, Any, Optional, List, Tuple
from ion_flux.compiler._2_middle_end.topology import TopologyAnalyzer
from ion_flux.compiler._3_backend.compute_ir import (
    Expr, Stmt, Literal, Var, ArrayAccess, BinaryOp, FuncCall, Ternary,
    UnaryMinus, VarDecl, IfElse, Assign, UnstructuredRead, Reduction,
)
from ion_flux.compiler._3_backend.math_ir import (
    MathExpr, MathScalar, MathState, MathBinaryOp, MathUnaryOp, MathGrad,
    MathDt, MathEquation, MathNeumannBC, extract_math_state_names,
)
from ion_flux.compiler._3_backend.discretizer_indexing import (
    resolve_axis, _simplify_idx_expr, _narrow_then_bounds, _narrow_else_bounds,
    IndexManager, MeshMetrics,
)
from ion_flux.compiler._3_backend.discretizer_cse import hoist_cse_and_reductions


class StateSampler:
    """
    Handles memory array sampling into y[] and ydot[], cell-to-face interpolation,
    and Dirichlet boundary condition replacements.
    """

    def __init__(self, layout: Any, topo: TopologyAnalyzer, dirichlet_bcs: Optional[Dict[str, Dict[str, MathExpr]]] = None):
        self.layout = layout
        self.topo = topo
        self.dirichlet_bcs = dirichlet_bcs or {}

    def sample_cell(self, node: MathState, idx_mgr: IndexManager, force_ydot: bool = False) -> Expr:
        """Directly samples a cell-centered state from y[] or ydot[]."""
        flat_idx = idx_mgr.get_flat_index(node.domain_name)
        array_name = "ydot" if (node.is_ydot or force_ydot) else "y"
        idx_expr = Literal(node.offset) if not node.domain_name else BinaryOp("+", Literal(node.offset), flat_idx)
        return ArrayAccess(array_name, idx_expr, symbol=node.name, base_offset=node.offset)

    def sample_face(
        self,
        node: MathState,
        idx_mgr: IndexManager,
        face: str,
        current_axis: str,
        lower_expr_fn: Any,
        force_ydot: bool = False
    ) -> Expr:
        """
        Interpolates cell-centered states to cell faces: (y[i] + y[i +- 1]) / 2.
        Intercepts boundary faces governed by explicit Dirichlet constraints.
        """
        base_access = self.sample_cell(node, idx_mgr, force_ydot)

        base_axis = resolve_axis(self.topo, current_axis)
        res = self.topo.domains.get(current_axis, {}).get("resolution", 1)
        start = self.topo.domains.get(current_axis, {}).get("start_idx", 0)

        idx_local = idx_mgr.get_local(base_axis)
        shifted_expr = BinaryOp("+", idx_local, Literal(1)) if face == "right" else BinaryOp("-", idx_local, Literal(1))
        idx_shifted = idx_mgr.clone()
        idx_shifted.register(base_axis, shifted_expr)

        neighbor_idx = idx_shifted.get_flat_index(node.domain_name)
        array_name = "ydot" if (node.is_ydot or force_ydot) else "y"
        n_idx_expr = Literal(node.offset) if not node.domain_name else BinaryOp("+", Literal(node.offset), neighbor_idx)
        neighbor_access = ArrayAccess(array_name, n_idx_expr, symbol=node.name, base_offset=node.offset)
        interpolated = BinaryOp("*", Literal(0.5), BinaryOp("+", base_access, neighbor_access))

        dirichlet_bcs = self.dirichlet_bcs.get(node.name)
        if dirichlet_bcs:
            local_idx = _simplify_idx_expr(BinaryOp("-", idx_mgr.get_local(base_axis), Literal(start)))
            if face == "left" and "left" in dirichlet_bcs:
                is_edge = BinaryOp("==", local_idx, Literal(0))
                boundary_ir = lower_expr_fn(dirichlet_bcs["left"], idx_mgr, current_axis)
                return Ternary(is_edge, boundary_ir, interpolated)

            if face == "right" and "right" in dirichlet_bcs:
                is_edge = BinaryOp("==", local_idx, Literal(res - 1))
                boundary_ir = lower_expr_fn(dirichlet_bcs["right"], idx_mgr, current_axis)
                return Ternary(is_edge, boundary_ir, interpolated)

        return interpolated


class PiecewiseFluxStitcher:
    """
    Enforces flux conservation across piecewise regional interfaces by applying
    a distance-weighted harmonic mean at adjacent boundary faces:
      F = 1 / (w_a / F_a + w_b / F_b),  w_a = d_a / (d_a + d_b)
    """

    def __init__(self, topo: TopologyAnalyzer, layout: Any = None):
        self.topo = topo
        self.layout = layout

    def interface_weights(self, reg_left: Any, reg_right: Any, axis_name: str) -> Tuple[float, float]:
        """Computes normalized half-cell distance fractions (w_left, w_right) at an interface."""
        base_axis = self.topo.get_base_axis(axis_name)
        parent_info = self.topo.domains.get(base_axis, {})
        left_info = self.topo.domains.get(reg_left.domain_name, {})
        p_bounds = parent_info.get("bounds")
        l_bounds = left_info.get("bounds")
        mesh_offs = getattr(self.layout, "mesh_offsets", {}).get(base_axis, {})
        mesh_cache = getattr(self.layout, "mesh_cache", None)
        if not p_bounds or not l_bounds or "w_centers" not in mesh_offs or not mesh_cache:
            return 0.5, 0.5
        l_phys = float(p_bounds[1] - p_bounds[0])
        if l_phys <= 0.0:
            return 0.5, 0.5
        u_iface = (float(l_bounds[1]) - float(p_bounds[0])) / l_phys
        c_off = mesh_offs["w_centers"]
        idx_l = reg_left.end_idx - 1
        idx_r = reg_right.start_idx
        if idx_l < 0 or (c_off + idx_l) not in mesh_cache or (c_off + idx_r) not in mesh_cache:
            return 0.5, 0.5
        d_l = max(u_iface - float(mesh_cache[c_off + idx_l]), 1e-15)
        d_r = max(float(mesh_cache[c_off + idx_r]) - u_iface, 1e-15)
        total = d_l + d_r
        return d_l / total, d_r / total

    def harmonic_mean(self, flux_a: Expr, flux_b: Expr, w_a: float = 0.5, w_b: float = 0.5) -> Expr:
        """Emits a call to the stabilized resistance-weighted harmonic mean helper."""
        if abs(w_a - 0.5) < 1e-12 and abs(w_b - 0.5) < 1e-12:
            return FuncCall("ion_flux_harmonic", [flux_a, flux_b])
        return FuncCall("ion_flux_harmonic", [flux_a, flux_b, Literal(w_a), Literal(w_b)])


class SpatialStencils:
    """
    Implements discrete finite-volume spatial operators for 1D slabs,
    cylindrical shells, spherical shells, and 3D unstructured CSR graphs.
    """

    def __init__(
        self,
        metrics: MeshMetrics,
        stitcher: PiecewiseFluxStitcher,
        topo: TopologyAnalyzer,
        layout: Any,
        neumann_bcs: Optional[Dict[str, Dict[str, MathNeumannBC]]] = None,
        discretizer: Optional[Any] = None,
    ):
        self.metrics = metrics
        self.stitcher = stitcher
        self.topo = topo
        self.layout = layout
        self.neumann_bcs = neumann_bcs or {}
        self.discretizer = discretizer

    def gradient(
        self,
        child: MathExpr,
        axis_name: Optional[str],
        idx_mgr: IndexManager,
        face: Optional[str],
        current_eq: Optional[MathEquation],
        lower_expr_fn: Any
    ) -> Expr:
        """
        Computes finite-volume spatial gradients:
          Face Gradient:   (c[i+1] - c[i]) / dx
          Center Gradient: (c[i+1] - c[i-1]) / (dx_left + dx_right)
        """
        base_axis = resolve_axis(self.topo, axis_name)
        coord_sys = self.topo.domains.get(base_axis, {}).get("coord_sys", "cartesian") if base_axis else "cartesian"

        if coord_sys == "unstructured":
            return Literal(0.0)

        res = self.topo.domains.get(base_axis, {}).get("resolution", 1) if base_axis else 1
        idx_expr = idx_mgr.get_local(base_axis) if base_axis else Literal(0)

        if face in ("left", "right"):
            shifted_expr = BinaryOp("+", idx_expr, Literal(1)) if face == "right" else BinaryOp("-", idx_expr, Literal(1))
            idx_shifted = idx_mgr.clone()
            idx_shifted.register(base_axis, shifted_expr)

            c_shifted = lower_expr_fn(child, idx_shifted, axis_name, face=None, current_eq=current_eq)
            c_current = lower_expr_fn(child, idx_mgr, axis_name, face=None, current_eq=current_eq)

            face_idx = idx_expr if face == "right" else BinaryOp("-", idx_expr, Literal(1))
            dist_safe = self.metrics.face_dx(base_axis, face_idx, res, var_bounds=idx_mgr.var_bounds)

            if face == "right":
                return BinaryOp("/", BinaryOp("-", c_shifted, c_current), dist_safe)
            return BinaryOp("/", BinaryOp("-", c_current, c_shifted), dist_safe)

        idx_right = idx_mgr.clone()
        idx_left = idx_mgr.clone()
        idx_right.register(base_axis, BinaryOp("+", idx_expr, Literal(1)))
        idx_left.register(base_axis, BinaryOp("-", idx_expr, Literal(1)))

        val_right = lower_expr_fn(child, idx_right, axis_name, face=None, current_eq=current_eq)
        val_left = lower_expr_fn(child, idx_left, axis_name, face=None, current_eq=current_eq)
        dist_safe = self.metrics.node_span_dx(base_axis, idx_expr, res, var_bounds=idx_mgr.var_bounds)

        return BinaryOp("/", BinaryOp("-", val_right, val_left), dist_safe)

    def _emit_face_flux(
        self,
        child: MathExpr,
        axis_name: str,
        idx_mgr: IndexManager,
        face: str,
        current_eq: Optional[MathEquation],
        flux_var: str,
    ) -> List[Stmt]:
        d = self.discretizer
        saved_sink = d._stmt_sink
        try:
            def eval_with_sink(fn: Any) -> Tuple[List[Stmt], Expr]:
                local_sink: List[Stmt] = []
                d._stmt_sink = local_sink
                expr = fn()
                return local_sink, expr

            bc_info = (
                self.neumann_bcs.get(child.bc_id, {}).get(face)
                if getattr(child, "bc_id", None) else None
            )

            neighbor = None
            if current_eq and current_eq.is_piecewise and current_eq.current_region:
                cr = current_eq.current_region
                for nb in (current_eq.regions or []):
                    if face == "right" and nb.start_idx == cr.end_idx and nb.div_flux:
                        neighbor = nb
                        break
                    if face == "left" and nb.end_idx == cr.start_idx and nb.div_flux:
                        neighbor = nb
                        break

            def cse_assign_stmts(target_var: str, expr: Expr) -> List[Stmt]:
                return hoist_cse_and_reductions(Assign(Var(target_var), expr), d._next_cse_id)

            def cse_var_stmts(target_var: str, expr: Expr) -> List[Stmt]:
                stmts = hoist_cse_and_reductions(Assign(Var(target_var), expr), d._next_cse_id)
                last = stmts[-1]
                if isinstance(last, Assign):
                    stmts[-1] = VarDecl("const double", target_var, last.rhs)
                return stmts

            if bc_info is not None:
                bc_axis = resolve_axis(self.topo, bc_info.domain) or axis_name
                res = self.topo.domains.get(bc_axis, {}).get("resolution", 1)
                start = self.topo.domains.get(bc_axis, {}).get("start_idx", 0)
                base_ax = self.topo.get_base_axis(bc_axis)
                edge_idx = start if face == "left" else start + res - 1
                cond = d._simplify_eq_cond(idx_mgr.get_local(base_ax), edge_idx, idx_mgr.var_bounds)
                if cond is True:
                    bc_sink, bc_ir = eval_with_sink(
                        lambda: d.lower_expr(bc_info.expr, idx_mgr, axis_name, face=None, current_eq=current_eq)
                    )
                    return bc_sink + cse_var_stmts(flux_var, bc_ir)
                if cond is not False:
                    then_mgr = _narrow_then_bounds(idx_mgr, cond)
                    else_mgr = _narrow_else_bounds(idx_mgr, cond)
                    bc_sink, bc_ir = eval_with_sink(
                        lambda: d.lower_expr(bc_info.expr, then_mgr, axis_name, face=None, current_eq=current_eq)
                    )
                    bulk_sink, bulk_ir = eval_with_sink(
                        lambda: d._dispatch(child, else_mgr, axis_name, face, current_eq)
                    )
                    bc_stmts = bc_sink + cse_assign_stmts(flux_var, bc_ir)
                    bulk_stmts = bulk_sink + cse_assign_stmts(flux_var, bulk_ir)
                    if (
                        len(bc_stmts) == 1 and isinstance(bc_stmts[0], Assign)
                        and len(bulk_stmts) == 1 and isinstance(bulk_stmts[0], Assign)
                    ):
                        return [VarDecl("const double", flux_var, Ternary(cond, bc_stmts[0].rhs, bulk_stmts[0].rhs))]
                    return [
                        VarDecl("double", flux_var, Literal(0.0)),
                        IfElse(cond, bc_stmts, bulk_stmts),
                    ]

            if neighbor is not None:
                cr = current_eq.current_region
                base_ax = self.topo.get_base_axis(axis_name)
                bnd_idx = (cr.end_idx - 1) if face == "right" else cr.start_idx
                bnd_cond = d._simplify_eq_cond(idx_mgr.get_local(base_ax), bnd_idx, idx_mgr.var_bounds)
                if bnd_cond is False:
                    bulk_sink, bulk_ir = eval_with_sink(
                        lambda: d._dispatch(child, idx_mgr, axis_name, face, current_eq)
                    )
                    return bulk_sink + cse_var_stmts(flux_var, bulk_ir)

                then_mgr = _narrow_then_bounds(idx_mgr, bnd_cond)
                else_mgr = _narrow_else_bounds(idx_mgr, bnd_cond)
                bnd_sink, this_flux_bnd = eval_with_sink(
                    lambda: d._dispatch(child, then_mgr, axis_name, face, current_eq)
                )
                nb_sink, nb_flux = eval_with_sink(
                    lambda: d.lower_expr(neighbor.div_flux, then_mgr, axis_name, face=face, current_eq=current_eq)
                )
                if face == "right":
                    w_l, w_r = self.stitcher.interface_weights(cr, neighbor, axis_name)
                    w_a, w_b = w_l, w_r
                else:
                    w_l, w_r = self.stitcher.interface_weights(neighbor, cr, axis_name)
                    w_a, w_b = w_r, w_l
                fa_var = f"_fa_{d._next_cse_id()}"
                fb_var = f"_fb_{d._next_cse_id()}"
                then_stmts = (
                    bnd_sink
                    + nb_sink
                    + cse_var_stmts(fa_var, this_flux_bnd)
                    + cse_var_stmts(fb_var, nb_flux)
                    + [Assign(Var(flux_var), self.stitcher.harmonic_mean(Var(fa_var), Var(fb_var), w_a=w_a, w_b=w_b))]
                )
                if bnd_cond is True:
                    return [VarDecl("double", flux_var, Literal(0.0))] + then_stmts
                bulk_sink, this_flux_bulk = eval_with_sink(
                    lambda: d._dispatch(child, else_mgr, axis_name, face, current_eq)
                )
                return [
                    VarDecl("double", flux_var, Literal(0.0)),
                    IfElse(bnd_cond, then_stmts, bulk_sink + cse_assign_stmts(flux_var, this_flux_bulk)),
                ]

            bulk_sink, bulk_ir = eval_with_sink(
                lambda: d._dispatch(child, idx_mgr, axis_name, face, current_eq)
            )
            return bulk_sink + cse_var_stmts(flux_var, bulk_ir)
        finally:
            d._stmt_sink = saved_sink

    def divergence(
        self,
        child: MathExpr,
        axis_name: Optional[str],
        idx_mgr: IndexManager,
        current_eq: Optional[MathEquation],
        lower_expr_fn: Any
    ) -> Expr:
        """
        Computes finite volume flux divergence:
          div(N) = (A_right * N_right - A_left * N_left) / V_node
        """
        base_axis = resolve_axis(self.topo, axis_name)
        coord_sys = self.topo.domains.get(base_axis, {}).get("coord_sys", "cartesian") if base_axis else "cartesian"

        if coord_sys == "unstructured":
            return self._unstructured_divergence(child, axis_name, idx_mgr, current_eq, lower_expr_fn)

        if self.discretizer is None or self.discretizer._stmt_sink is None:
            raise RuntimeError("SpatialStencils.divergence requires an active discretizer statement sink.")

        d = self.discretizer
        div_id = d._next_cse_id()
        r_var = f"_flux_r_{div_id}"
        l_var = f"_flux_l_{div_id}"
        d_var = f"_div_{div_id}"

        d._stmt_sink.extend(self._emit_face_flux(child, axis_name or "", idx_mgr, "right", current_eq, r_var))
        d._stmt_sink.extend(self._emit_face_flux(child, axis_name or "", idx_mgr, "left", current_eq, l_var))

        idx_expr = idx_mgr.get_local(base_axis)
        area_left = self.metrics.face_area(base_axis, idx_expr)
        area_right = self.metrics.face_area(base_axis, BinaryOp("+", idx_expr, Literal(1)))
        vol_safe = self.metrics.scaled_cell_volume(base_axis, idx_expr)
        net_flux = BinaryOp("-", BinaryOp("*", area_right, Var(r_var)), BinaryOp("*", area_left, Var(l_var)))
        d._stmt_sink.append(VarDecl("const double", d_var, BinaryOp("/", net_flux, vol_safe)))
        return Var(d_var)

    def _unstructured_divergence(
        self,
        child: MathExpr,
        axis_name: str,
        idx_mgr: IndexManager,
        current_eq: Optional[MathEquation],
        lower_expr_fn: Any
    ) -> Expr:
        """Evaluates divergence on 3D unstructured CSR tetrahedral graphs with boundary flux injection."""
        offsets = self.layout.mesh_offsets[axis_name]
        rp_off = Literal(offsets["row_ptr"])
        ci_off = Literal(offsets["col_ind"])
        w_off = Literal(offsets["weights"])

        state_names = extract_math_state_names(child)
        if not state_names:
            raise ValueError(f"Could not resolve a primary State target from MathExpr: {child}")

        state_offset = Literal(self.layout.state_offsets[state_names[0]][0])
        idx_expr = idx_mgr.get_local(self.topo.get_base_axis(axis_name))

        bulk_div = UnstructuredRead(state_offset, rp_off, ci_off, w_off, idx_expr)
        multiplier = lower_expr_fn(self._strip_grad(child), idx_mgr, axis_name, current_eq=current_eq)
        result_ir = BinaryOp("*", multiplier, bulk_div)

        bc_id = getattr(child, "bc_id", None)
        if bc_id:
            bc_map = self.neumann_bcs.get(bc_id, {})
            for surface_tag in ("left", "right", "top", "bottom"):
                if surface_tag in offsets.get("surfaces", {}) and surface_tag in bc_map:
                    bc_val = lower_expr_fn(bc_map[surface_tag].expr, idx_mgr, axis_name)
                    mask = ArrayAccess("m", BinaryOp("+", Literal(offsets["surfaces"][surface_tag]), idx_expr))

                    if "volumes" in offsets:
                        vol = FuncCall(
                            "std::max",
                            [Literal("1e-30"), ArrayAccess("m", BinaryOp("+", Literal(offsets["volumes"]), idx_expr))]
                        )
                        flux_injection = BinaryOp("/", BinaryOp("*", bc_val, mask), vol)
                    else:
                        flux_injection = BinaryOp("*", bc_val, mask)

                    result_ir = BinaryOp("+", result_ir, flux_injection)

        return result_ir

    def _strip_grad(self, expr: MathExpr) -> MathExpr:
        """Strips MathGrad nodes from flux expressions for unstructured divergence assembly."""
        match expr:
            case MathGrad():
                return MathScalar(1.0)
            case MathBinaryOp(op=op, left=left, right=right):
                return MathBinaryOp(op, self._strip_grad(left), self._strip_grad(right))
            case MathUnaryOp(op=op, child=child):
                return MathUnaryOp(op, self._strip_grad(child))
            case _:
                return expr


class AleKinematics:
    """
    Computes grid deformation velocities and geometric dilution terms for
    Arbitrary Lagrangian-Eulerian (ALE) moving mesh problems:
      dilution = -y * (dim_mult * L_dot / L)
    """

    def __init__(self, dynamic_domain_bindings: Dict[str, Dict[str, Any]], state_map: Dict[str, Any], layout: Any):
        self.dynamic_domain_bindings = dynamic_domain_bindings
        self.state_map = state_map
        self.layout = layout

    def generate_dilution_terms(
        self,
        state_name: str,
        idx_mgr: IndexManager,
        current_axis: Optional[str],
        lower_expr_fn: Any,
    ) -> List[Expr]:
        """Calculates ALE dilution terms if the state's domain is dynamically bound to a moving boundary."""
        dilution_terms: List[Expr] = []
        domain = getattr(self.state_map.get(state_name), "domain", None)
        if not domain:
            return dilution_terms

        coord_sys = getattr(domain, "coord_sys", "cartesian")
        dim_multiplier = 3.0 if coord_sys == "spherical" else (2.0 if coord_sys == "cylindrical" else 1.0)

        for domain_name, binding in self.dynamic_domain_bindings.items():
            if domain.name == domain_name:
                rhs_math_ir = binding["rhs_expr"]
                length_expr = lower_expr_fn(rhs_math_ir, idx_mgr, current_axis)
                length_velocity_expr = lower_expr_fn(MathDt(rhs_math_ir), idx_mgr, current_axis)

                state_offset = self.layout.state_offsets[state_name][0]
                flat_idx = idx_mgr.get_flat_index(domain_name)
                y_access = ArrayAccess("y", BinaryOp("+", Literal(state_offset), flat_idx), symbol=state_name, base_offset=state_offset)

                safe_length = FuncCall("std::max", [Literal(1e-12), length_expr])
                divergence_v = BinaryOp("*", Literal(dim_multiplier), BinaryOp("/", length_velocity_expr, safe_length))

                dilution_terms.append(BinaryOp("*", UnaryMinus(y_access), divergence_v))

        return dilution_terms


class IntegralQuadrature:
    """Lowers multidimensional integral reductions into discrete control-volume summations."""

    def __init__(self, metrics: MeshMetrics, topo: TopologyAnalyzer, layout: Any, discretizer: Optional[Any] = None):
        self.metrics = metrics
        self.topo = topo
        self.layout = layout
        self.discretizer = discretizer
        self._reduction_counter = 0

    def lower_integral(
        self,
        child: MathExpr,
        over_domain: str,
        idx_mgr: IndexManager,
        lower_expr_fn: Any
    ) -> Expr:
        """Constructs an unrolled discrete summation loop accumulating over control volumes: sum(c * dV)."""
        axes = self.topo.get_axes(over_domain)
        reduction_idx_mgr = idx_mgr.clone()
        integral_id = self._reduction_counter
        self._reduction_counter += 1

        loops: List[Tuple[str, Expr]] = []
        volume_exprs: List[Expr] = []

        for axis in axes:
            base_axis = self.topo.get_base_axis(axis)
            start_idx = self.topo.domains.get(axis, {}).get("start_idx", 0)
            res = self.topo.domains.get(axis, {}).get("resolution", 1)
            iter_var = f"i_{integral_id}_{axis}"

            loops.append((iter_var, Literal(res)))
            reduction_idx_mgr.var_bounds[iter_var] = (0, max(res - 1, 0))
            reduction_idx_mgr.register(base_axis, BinaryOp("+", Var(iter_var), Literal(start_idx)))
            volume_exprs.append(self._get_volume_weight(axis, base_axis, iter_var, start_idx))

        red_sink: List[Stmt] = []
        saved_sink = self.discretizer._stmt_sink if self.discretizer is not None else None
        if self.discretizer is not None:
            self.discretizer._stmt_sink = red_sink
        try:
            child_ir = lower_expr_fn(child, reduction_idx_mgr, current_axis=axes[-1] if axes else None)
        finally:
            if self.discretizer is not None:
                self.discretizer._stmt_sink = saved_sink
        return Reduction(loops, child_ir, volume_exprs, pre_stmts=red_sink)

    def _get_volume_weight(self, axis: str, base_axis: str, iter_var: str, start_idx: int) -> Expr:
        resolved_axis = resolve_axis(self.topo, base_axis or axis)
        coord_sys = self.topo.domains.get(resolved_axis, {}).get("coord_sys", "cartesian")

        if coord_sys == "unstructured":
            if resolved_axis in self.layout.mesh_offsets and "volumes" in self.layout.mesh_offsets[resolved_axis]:
                vol_offset = self.layout.mesh_offsets[resolved_axis]["volumes"]
                return ArrayAccess("m", BinaryOp("+", Literal(vol_offset), Var(iter_var)), symbol=resolved_axis, field="volumes", base_offset=vol_offset)
            return Literal(1.0)

        dim_exponent = 3.0 if coord_sys == "spherical" else (2.0 if coord_sys == "cylindrical" else 1.0)
        vol_offset = self.layout.mesh_offsets[resolved_axis]["w_V_nodes"]
        idx_sum = Var(iter_var) if start_idx == 0 else BinaryOp("+", Literal(start_idx), Var(iter_var))
        volume_weight = ArrayAccess("m", BinaryOp("+", Literal(vol_offset), idx_sum), symbol=resolved_axis, field="w_V_nodes", base_offset=vol_offset)

        l_phys = self.metrics.domain_length(resolved_axis)
        scale_factor = l_phys if dim_exponent == 1.0 else FuncCall("std::pow", [l_phys, Literal(dim_exponent)])
        return BinaryOp("*", volume_weight, scale_factor)
