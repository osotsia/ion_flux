"""
Index linearization, loop-bound narrowing, and FVM mesh metric accessors.
"""

from typing import Dict, Any, Optional, List, Tuple
from ion_flux.compiler._2_middle_end.topology import TopologyAnalyzer
from ion_flux.compiler._3_backend.compute_ir import (
    Expr, Literal, Var, ArrayAccess, BinaryOp, FuncCall,
)


def resolve_axis(topo: TopologyAnalyzer, axis_name: Optional[str]) -> Optional[str]:
    """Resolves an axis name (including composite cross-products) to its fundamental 1D base axis."""
    if not axis_name:
        return None
    axes = topo.get_axes(axis_name)
    if axes:
        return topo.get_base_axis(axes[-1])
    return topo.get_base_axis(axis_name)


def _simplify_idx_expr(expr: Expr) -> Expr:
    """Fold affine integer offsets: (x + c1) - c2 -> x + (c1 - c2)."""
    match expr:
        case BinaryOp(op="+" | "-" as op, left=l, right=r):
            sl = _simplify_idx_expr(l)
            sr = _simplify_idx_expr(r)
            if isinstance(sl, Literal) and isinstance(sr, Literal):
                try:
                    lv, rv = int(float(sl.val)), int(float(sr.val))
                    return Literal(lv + rv if op == "+" else lv - rv)
                except (TypeError, ValueError):
                    return BinaryOp(op, sl, sr)
            if isinstance(sr, Literal):
                try:
                    rv = int(float(sr.val))
                except (TypeError, ValueError):
                    return BinaryOp(op, sl, sr)
                if rv == 0:
                    return sl
                if op == "-" and rv < 0:
                    return _simplify_idx_expr(BinaryOp("+", sl, Literal(-rv)))
                if isinstance(sl, BinaryOp) and sl.op in ("+", "-") and isinstance(sl.right, Literal):
                    try:
                        c1 = int(float(sl.right.val)) * (1 if sl.op == "+" else -1)
                        c2 = rv * (1 if op == "+" else -1)
                        total = c1 + c2
                        if total == 0:
                            return sl.left
                        if total > 0:
                            return BinaryOp("+", sl.left, Literal(total))
                        return BinaryOp("-", sl.left, Literal(-total))
                    except (TypeError, ValueError):
                        pass
            return BinaryOp(op, sl, sr)
        case _:
            return expr


def _eval_idx_bounds(expr: Expr, var_bounds: Optional[Dict[str, Tuple[int, int]]]) -> Optional[Tuple[int, int]]:
    """Computes conservative inclusive [min, max] integer bounds for an index expression."""
    match expr:
        case Literal(val=v):
            try:
                iv = int(float(v))
                return (iv, iv)
            except (TypeError, ValueError):
                return None
        case Var(name=n):
            return var_bounds.get(n) if var_bounds else None
        case BinaryOp(op="+", left=l, right=r):
            bl = _eval_idx_bounds(l, var_bounds)
            br = _eval_idx_bounds(r, var_bounds)
            return (bl[0] + br[0], bl[1] + br[1]) if (bl and br) else None
        case BinaryOp(op="-", left=l, right=r):
            bl = _eval_idx_bounds(l, var_bounds)
            br = _eval_idx_bounds(r, var_bounds)
            return (bl[0] - br[1], bl[1] - br[0]) if (bl and br) else None
        case BinaryOp(op="*", left=l, right=r):
            bl = _eval_idx_bounds(l, var_bounds)
            br = _eval_idx_bounds(r, var_bounds)
            if bl and br and bl[0] >= 0 and br[0] >= 0:
                return (bl[0] * br[0], bl[1] * br[1])
            return None
        case _:
            return None


def _clamp_or_direct(idx_expr: Expr, bound: int, var_bounds: Optional[Dict[str, Tuple[int, int]]]) -> Expr:
    clean = _simplify_idx_expr(idx_expr)
    b = _eval_idx_bounds(clean, var_bounds)
    if b is not None and 0 <= b[0] and b[1] < bound:
        return clean
    return FuncCall("CLAMP", [clean, Literal(bound)])


def _unpack_eq_var(cond: Any) -> Optional[Tuple[str, int]]:
    if not isinstance(cond, BinaryOp) or cond.op != "==" or not isinstance(cond.right, Literal):
        return None
    try:
        target = int(float(cond.right.val))
    except (TypeError, ValueError):
        return None
    match cond.left:
        case Var(name=n):
            return n, target
        case BinaryOp(op="+", left=Var(name=n), right=Literal(val=c)):
            return n, target - int(float(c))
        case BinaryOp(op="-", left=Var(name=n), right=Literal(val=c)):
            return n, target + int(float(c))
        case _:
            return None


def _narrow_then_bounds(idx_mgr: "IndexManager", cond: Any) -> "IndexManager":
    unpacked = _unpack_eq_var(cond)
    if not unpacked:
        return idx_mgr
    var_name, val = unpacked
    if var_name not in idx_mgr.var_bounds:
        return idx_mgr
    lo, hi = idx_mgr.var_bounds[var_name]
    if lo <= val <= hi and lo < hi:
        narrowed = idx_mgr.clone()
        narrowed.var_bounds[var_name] = (val, val)
        return narrowed
    return idx_mgr


def _narrow_else_bounds(idx_mgr: "IndexManager", cond: Any) -> "IndexManager":
    unpacked = _unpack_eq_var(cond)
    if not unpacked:
        return idx_mgr
    var_name, val = unpacked
    if var_name not in idx_mgr.var_bounds:
        return idx_mgr
    lo, hi = idx_mgr.var_bounds[var_name]
    if val == lo and lo < hi:
        narrowed = idx_mgr.clone()
        narrowed.var_bounds[var_name] = (lo + 1, hi)
        return narrowed
    if val == hi and lo < hi:
        narrowed = idx_mgr.clone()
        narrowed.var_bounds[var_name] = (lo, hi - 1)
        return narrowed
    return idx_mgr


class IndexManager:
    """
    Manages active loop variable contexts and linearizes N-dimensional
    domain coordinates into flat, 1D contiguous memory strides.
    """

    def __init__(self, topo: TopologyAnalyzer):
        self.topo = topo
        self.active_indices: Dict[str, Expr] = {}
        self.var_bounds: Dict[str, Tuple[int, int]] = {}

    def register(self, axis: str, expr: Expr) -> None:
        """Binds a spatial coordinate axis to an active index expression."""
        base_axis = self.topo.get_base_axis(axis)
        self.active_indices[base_axis] = expr

    def get_local(self, axis: str) -> Expr:
        """Retrieves the active index expression for a given axis (defaults to 0)."""
        base_axis = self.topo.get_base_axis(axis)
        return self.active_indices.get(base_axis, Literal(0))

    def get_flat_index(self, domain_name: Optional[str]) -> Expr:
        """
        Computes the linearized 1D stride offset for a multidimensional domain:
          flat_idx = sum((local_idx[axis] - start_idx[axis]) * stride[axis])
        """
        if not domain_name:
            return Literal(0)

        axes = self.topo.get_axes(domain_name)
        strides = self.topo.get_strides(domain_name)

        terms: List[Expr] = []
        for axis in axes:
            base_axis = self.topo.get_base_axis(axis)
            abs_idx = self.active_indices.get(base_axis, Literal(0))

            start_idx = self.topo.domains.get(axis, {}).get("start_idx", 0)
            res = self.topo.domains.get(axis, {}).get("resolution", 1)

            if start_idx == 0:
                local_idx = abs_idx
            elif isinstance(abs_idx, BinaryOp) and abs_idx.op == "+" and isinstance(abs_idx.right, Literal) and abs_idx.right.val == start_idx:
                local_idx = abs_idx.left
            elif isinstance(abs_idx, Literal):
                local_idx = Literal(int(abs_idx.val) - start_idx)
            else:
                local_idx = BinaryOp("-", abs_idx, Literal(start_idx))

            local_idx = _simplify_idx_expr(local_idx)
            bounds = _eval_idx_bounds(local_idx, self.var_bounds)
            if isinstance(local_idx, Literal):
                clamped_idx = Literal(max(0, min(int(local_idx.val), res - 1)))
            elif bounds is not None and 0 <= bounds[0] and bounds[1] < res:
                clamped_idx = local_idx
            elif isinstance(local_idx, Var) and local_idx.name == f"idx_{axis}":
                clamped_idx = local_idx
            else:
                clamped_idx = FuncCall("CLAMP", [local_idx, Literal(res)])

            stride = strides[axis]
            if stride > 1:
                terms.append(BinaryOp("*", clamped_idx, Literal(stride)))
            else:
                terms.append(clamped_idx)

        if not terms:
            return Literal(0)

        flat_expr = terms[0]
        for term in terms[1:]:
            flat_expr = BinaryOp("+", flat_expr, term)
        return _simplify_idx_expr(flat_expr)

    def clone(self) -> "IndexManager":
        """Creates an independent copy of active index bindings."""
        cloned = IndexManager(self.topo)
        cloned.active_indices = self.active_indices.copy()
        cloned.var_bounds = self.var_bounds.copy()
        return cloned


class MeshMetrics:
    """
    Encapsulates raw C-array pointer arithmetic (`m[...]`) into physical
    finite-volume quantities: control volume sizes, face areas, and node spacings.
    """

    def __init__(self, layout: Any, topo: TopologyAnalyzer, dynamic_domains: Optional[Dict[str, Any]] = None):
        self.layout = layout
        self.topo = topo
        self.dynamic_domains = dynamic_domains or {}

    def _is_strictly_positive_metric(self, base_axis: Optional[str], field: str) -> bool:
        if not base_axis or base_axis in self.dynamic_domains:
            return False
        mesh_cache = getattr(self.layout, "mesh_cache", None)
        if not mesh_cache:
            return False
        bounds = self.topo.domains.get(base_axis, {}).get("bounds", (0.0, 1.0))
        l_phys = float(bounds[1] - bounds[0])
        if l_phys <= 0.0:
            return False
        offs = self.layout.mesh_offsets.get(base_axis, {})
        if field not in offs:
            return False
        start = offs[field]
        res = self.topo.domains.get(base_axis, {}).get("resolution", 1)
        count = max(res - 1, 0) if field == "w_dx_faces" else res
        if count == 0:
            return False
        min_w = min(mesh_cache.get(start + k, 0.0) for k in range(count))
        return (l_phys * min_w) > 1e-29

    def domain_length(self, base_axis: Optional[str]) -> Expr:
        """Returns the physical length variable for an axis (or default 1.0)."""
        return Var(f"L_phys_{base_axis}") if base_axis else Var("L_phys_default")

    def face_dx(self, base_axis: str, face_idx: Expr, resolution: int, var_bounds: Optional[Dict[str, Tuple[int, int]]] = None) -> Expr:
        """Returns the distance between cell centers across a given face."""
        off_w_dx = self.layout.mesh_offsets[base_axis]["w_dx_faces"]
        clamped_face = _clamp_or_direct(face_idx, max(resolution - 1, 1), var_bounds)
        w_dx = ArrayAccess("m", BinaryOp("+", Literal(off_w_dx), clamped_face), symbol=base_axis, field="w_dx_faces", base_offset=off_w_dx)
        prod = BinaryOp("*", self.domain_length(base_axis), w_dx)
        if self._is_strictly_positive_metric(base_axis, "w_dx_faces"):
            return prod
        return FuncCall("std::max", [Literal("1e-30"), prod])

    def node_span_dx(self, base_axis: str, node_idx: Expr, resolution: int, var_bounds: Optional[Dict[str, Tuple[int, int]]] = None) -> Expr:
        """Returns the total distance spanning across the cell (dx_left + dx_right)."""
        off_w_dx = self.layout.mesh_offsets[base_axis]["w_dx_faces"]
        clamped_r = _clamp_or_direct(node_idx, max(resolution - 1, 1), var_bounds)
        clamped_l = _clamp_or_direct(BinaryOp("-", node_idx, Literal(1)), max(resolution - 1, 1), var_bounds)
        w_dx_r = ArrayAccess("m", BinaryOp("+", Literal(off_w_dx), clamped_r), symbol=base_axis, field="w_dx_faces", base_offset=off_w_dx)
        w_dx_l = ArrayAccess("m", BinaryOp("+", Literal(off_w_dx), clamped_l), symbol=base_axis, field="w_dx_faces", base_offset=off_w_dx)
        prod = BinaryOp("*", self.domain_length(base_axis), BinaryOp("+", w_dx_r, w_dx_l))
        if self._is_strictly_positive_metric(base_axis, "w_dx_faces"):
            return prod
        return FuncCall("std::max", [Literal("1e-30"), prod])

    def face_area(self, base_axis: str, face_idx: Expr) -> Expr:
        """Returns the interfacial face area A_face at face_idx."""
        off_area = self.layout.mesh_offsets[base_axis]["w_A_faces"]
        return ArrayAccess("m", BinaryOp("+", Literal(off_area), _simplify_idx_expr(face_idx)), symbol=base_axis, field="w_A_faces", base_offset=off_area)

    def scaled_cell_volume(self, base_axis: str, node_idx: Expr) -> Expr:
        """Returns the control volume V_cell scaled by physical domain length."""
        off_vol = self.layout.mesh_offsets[base_axis]["w_V_nodes"]
        vol_node = ArrayAccess("m", BinaryOp("+", Literal(off_vol), node_idx), symbol=base_axis, field="w_V_nodes", base_offset=off_vol)
        prod = BinaryOp("*", vol_node, self.domain_length(base_axis))
        if self._is_strictly_positive_metric(base_axis, "w_V_nodes"):
            return prod
        return FuncCall("std::max", [Literal("1e-30"), prod])

    def cell_coordinate(self, base_axis: str, node_idx: Expr) -> Expr:
        """Returns the continuous physical coordinate at node_idx."""
        centers_offset = self.layout.mesh_offsets[base_axis]["w_centers"]
        normalized_center = ArrayAccess("m", BinaryOp("+", Literal(centers_offset), node_idx), symbol=base_axis, field="w_centers", base_offset=centers_offset)
        bounds = self.topo.domains.get(base_axis, {}).get("bounds", (0.0, 1.0))
        l_phys = self.domain_length(base_axis)
        return BinaryOp("+", Literal(bounds[0]), BinaryOp("*", l_phys, normalized_center))
