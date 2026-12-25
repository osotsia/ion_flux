"""
Common subexpression elimination (CSE) and discrete reduction hoisting for Compute IR.
"""

from typing import Callable, Dict, List, Tuple
from ion_flux.compiler._3_backend.compute_ir import (
    Expr, Stmt, Literal, Var, ArrayAccess, BinaryOp, FuncCall, Ternary,
    UnaryMinus, VarDecl, Assign, UnstructuredRead, Reduction,
)


def hoist_cse_and_reductions(assign: Assign, next_cse_id: Callable[[], int]) -> List[Stmt]:
    """
    Hoists Reduction/UnstructuredRead loops and repeated unconditional Compute IR
    subexpressions within a loop body into sequential VarDecl temporaries.
    Stops at Ternary branches to preserve conditional short-circuiting.
    """
    hoisted: List[Stmt] = []

    def hoist_loops(node: Expr) -> Expr:
        match node:
            case Reduction(loops=loops, child_expr=child_expr, vol_exprs=vol_exprs, pre_stmts=existing_pre):
                pre_stmts, clean_child = cse_expr(child_expr, next_cse_id)
                red = Reduction(loops, clean_child, vol_exprs, pre_stmts=list(existing_pre) + pre_stmts)
                name = f"_red_{next_cse_id()}"
                hoisted.append(VarDecl("double", name, red))
                return Var(name)
            case UnstructuredRead():
                name = f"_red_{next_cse_id()}"
                hoisted.append(VarDecl("const double", name, node))
                return Var(name)
            case Ternary(cond=c, true_val=tv, false_val=fv):
                return Ternary(hoist_loops(c), tv, fv)
            case BinaryOp(op=op, left=l, right=r):
                return BinaryOp(op, hoist_loops(l), hoist_loops(r))
            case UnaryMinus(expr=e):
                return UnaryMinus(hoist_loops(e))
            case FuncCall(func=f, args=args):
                return FuncCall(f, [hoist_loops(a) for a in args])
            case _:
                return node

    rhs_no_lambdas = hoist_loops(assign.rhs)
    cse_stmts, final_rhs = cse_expr(rhs_no_lambdas, next_cse_id)
    return hoisted + cse_stmts + [Assign(assign.lhs, final_rhs)]


def cse_expr(root: Expr, next_cse_id: Callable[[], int]) -> Tuple[List[Stmt], Expr]:
    """Deduplicates repeated unconditional subexpressions within an expression."""
    def expr_key(node: Expr) -> tuple:
        match node:
            case Literal(val=v):
                return ("L", v)
            case Var(name=n):
                return ("V", n)
            case ArrayAccess(array_name=arr, index=idx):
                return ("A", arr, expr_key(idx))
            case BinaryOp(op=op, left=l, right=r):
                return ("B", op, expr_key(l), expr_key(r))
            case UnaryMinus(expr=e):
                return ("N", expr_key(e))
            case FuncCall(func=f, args=args):
                return ("F", f, tuple(expr_key(a) for a in args))
            case Ternary(cond=c, true_val=tv, false_val=fv):
                return ("T", expr_key(c), expr_key(tv), expr_key(fv))
            case _:
                return ("O", id(node))

    def node_size(node: Expr) -> int:
        match node:
            case Literal() | Var():
                return 1
            case ArrayAccess(index=idx):
                return 1 + node_size(idx)
            case UnaryMinus(expr=e):
                return 1 + node_size(e)
            case BinaryOp(left=l, right=r):
                return 1 + node_size(l) + node_size(r)
            case FuncCall(args=args):
                return 1 + sum(node_size(a) for a in args)
            case _:
                return 1

    counts: Dict[tuple, int] = {}

    def count_unconditional(node: Expr) -> None:
        if isinstance(node, (BinaryOp, FuncCall)) and node_size(node) >= 5:
            k = expr_key(node)
            counts[k] = counts.get(k, 0) + 1
        match node:
            case BinaryOp(left=l, right=r):
                count_unconditional(l)
                count_unconditional(r)
            case UnaryMinus(expr=e):
                count_unconditional(e)
            case FuncCall(args=args):
                for a in args:
                    count_unconditional(a)
            case Ternary(cond=c):
                count_unconditional(c)

    count_unconditional(root)

    ancestor_max: Dict[tuple, int] = {}

    def propagate_dominance(node: Expr, max_hoisted_above: int) -> None:
        k = expr_key(node) if isinstance(node, (BinaryOp, FuncCall)) and node_size(node) >= 5 else None
        if k is not None:
            ancestor_max[k] = max(ancestor_max.get(k, 0), max_hoisted_above)
            cnt = counts.get(k, 0)
            if cnt >= 2 and cnt > max_hoisted_above:
                max_hoisted_above = cnt
        match node:
            case BinaryOp(left=l, right=r):
                propagate_dominance(l, max_hoisted_above)
                propagate_dominance(r, max_hoisted_above)
            case UnaryMinus(expr=e):
                propagate_dominance(e, max_hoisted_above)
            case FuncCall(args=args):
                for a in args:
                    propagate_dominance(a, max_hoisted_above)
            case Ternary(cond=c):
                propagate_dominance(c, max_hoisted_above)

    propagate_dominance(root, 0)

    cse_candidates = {k for k, c in counts.items() if c >= 2 and c > ancestor_max.get(k, 0)}
    if not cse_candidates:
        return [], root

    hoisted: List[Stmt] = []
    cse_aliases: Dict[tuple, Var] = {}

    def rewrite(node: Expr, in_ternary_branch: bool = False) -> Expr:
        if not in_ternary_branch:
            k = expr_key(node)
            if k in cse_aliases:
                return cse_aliases[k]

        new_node = node
        match node:
            case BinaryOp(op=op, left=l, right=r):
                new_node = BinaryOp(op, rewrite(l, in_ternary_branch), rewrite(r, in_ternary_branch))
            case UnaryMinus(expr=e):
                new_node = UnaryMinus(rewrite(e, in_ternary_branch))
            case FuncCall(func=f, args=args):
                new_node = FuncCall(f, [rewrite(a, in_ternary_branch) for a in args])
            case Ternary(cond=c, true_val=tv, false_val=fv):
                new_node = Ternary(
                    rewrite(c, in_ternary_branch),
                    rewrite(tv, True),
                    rewrite(fv, True),
                )

        if not in_ternary_branch:
            k = expr_key(node)
            if k in cse_candidates and k not in cse_aliases:
                vname = f"_cse_{next_cse_id()}"
                hoisted.append(VarDecl("const double", vname, new_node))
                vref = Var(vname)
                cse_aliases[k] = vref
                return vref
        return new_node

    final_rhs = rewrite(root, False)
    return hoisted, final_rhs


def deduplicate_top_level_reductions(stmts: List[Stmt]) -> List[Stmt]:
    """Reuses identical top-level (0D) Reduction loops across equations or observables."""
    def norm_key(node: Expr, loop_map: Dict[str, str]) -> tuple:
        match node:
            case Literal(val=v):
                return ("L", v)
            case Var(name=n):
                return ("V", loop_map.get(n, n))
            case ArrayAccess(array_name=arr, index=idx):
                return ("A", arr, norm_key(idx, loop_map))
            case BinaryOp(op=op, left=l, right=r):
                return ("B", op, norm_key(l, loop_map), norm_key(r, loop_map))
            case UnaryMinus(expr=e):
                return ("N", norm_key(e, loop_map))
            case FuncCall(func=f, args=args):
                return ("F", f, tuple(norm_key(a, loop_map) for a in args))
            case Ternary(cond=c, true_val=tv, false_val=fv):
                return ("T", norm_key(c, loop_map), norm_key(tv, loop_map), norm_key(fv, loop_map))
            case _:
                return ("O", id(node))

    def reduction_key(red: Reduction) -> tuple:
        lmap = {v: f"__lv_{i}" for i, (v, _) in enumerate(red.loops)}
        sub_map = dict(lmap)
        for ps in red.pre_stmts:
            if isinstance(ps, VarDecl):
                sub_map[ps.name] = f"__ps_{norm_key(ps.init, sub_map)}"
        loops_k = tuple((norm_key(end, lmap)) for _, end in red.loops)
        vols_k = tuple(norm_key(v, lmap) for v in red.vol_exprs)
        return (loops_k, vols_k, norm_key(red.child_expr, sub_map))

    def subst_vars(expr: Expr, aliases: Dict[str, str]) -> Expr:
        if not aliases:
            return expr
        match expr:
            case Var(name=n) if n in aliases:
                return Var(aliases[n])
            case ArrayAccess(array_name=a, index=idx, symbol=s, field=f, base_offset=bo):
                return ArrayAccess(a, subst_vars(idx, aliases), symbol=s, field=f, base_offset=bo)
            case BinaryOp(op=op, left=l, right=r):
                return BinaryOp(op, subst_vars(l, aliases), subst_vars(r, aliases))
            case UnaryMinus(expr=e):
                return UnaryMinus(subst_vars(e, aliases))
            case FuncCall(func=f, args=args):
                return FuncCall(f, [subst_vars(a, aliases) for a in args])
            case Ternary(cond=c, true_val=tv, false_val=fv):
                return Ternary(subst_vars(c, aliases), subst_vars(tv, aliases), subst_vars(fv, aliases))
            case _:
                return expr

    seen_reds: Dict[tuple, str] = {}
    var_aliases: Dict[str, str] = {}
    out: List[Stmt] = []
    for stmt in stmts:
        match stmt:
            case VarDecl(var_type=vt, name=name, init=Reduction() as red):
                rk = reduction_key(red)
                if rk in seen_reds:
                    var_aliases[name] = seen_reds[rk]
                else:
                    seen_reds[rk] = name
                    out.append(stmt)
            case VarDecl(var_type=vt, name=name, init=init):
                out.append(VarDecl(vt, name, subst_vars(init, var_aliases)))
            case Assign(lhs=lhs, rhs=rhs):
                out.append(Assign(lhs, subst_vars(rhs, var_aliases)))
            case _:
                out.append(stmt)
    return out
