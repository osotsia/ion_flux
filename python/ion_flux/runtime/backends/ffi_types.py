"""
Typed Python-side FFI payload dataclasses matching `rust/src/api/ffi_types.rs`
for PyO3 `FromPyObject` attribute extraction.
"""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, List, Optional, Tuple

if TYPE_CHECKING:
    from ion_flux.runtime.manifest import ExecutableManifest


@dataclass(slots=True)
class CprInput:
    color_seeds: List[List[float]]
    color_ptrs: List[int]
    color_rows: List[int]
    color_cols: List[int]
    dense_rows: List[int]

    @classmethod
    def from_cache(cls, cpr_cache: Tuple[List, List, List, List, List]) -> "CprInput":
        return cls(*cpr_cache)


@dataclass(slots=True)
class TriggerInput:
    has_trig: bool
    idx: int
    size: int
    is_obs: bool
    op: int
    val: float


@dataclass(slots=True)
class ProtocolStepInput:
    s_type: int
    target_val: float
    t_limit: float
    trig: TriggerInput
    p_mode: int
    p_i: int
    p_v: int


@dataclass(slots=True)
class ModelSpecInput:
    y0: List[float]
    ydot0: List[float]
    id: List[float]
    m_list: List[float]
    bandwidth: int
    spatial_diag: List[float]
    max_steps: List[float]
    n_obs: int

    @classmethod
    def from_manifest(
        cls,
        manifest: "ExecutableManifest",
        y0: List[float],
        ydot0: List[float],
        m_list: Optional[List[float]] = None,
    ) -> "ModelSpecInput":
        return cls(
            y0=y0,
            ydot0=ydot0,
            id=manifest.id_arr,
            m_list=m_list if m_list is not None else manifest.layout.get_mesh_data(),
            bandwidth=manifest.jacobian_bandwidth,
            spatial_diag=manifest.spatial_diag,
            max_steps=manifest.max_steps,
            n_obs=manifest.layout.n_obs,
        )


@dataclass(slots=True)
class SolverOptionsInput:
    record_tape: bool = False
    record_trace: bool = False
    rel_tol: Optional[float] = None
    abs_tol: Optional[float] = None
    max_newton_iters: Optional[int] = None
    max_workers: int = 1
    spatial_threads: int = 1
    show_progress: bool = True
    v_idx: int = -1
    is_realtime: bool = False


def serialize_protocols(
    manifest: "ExecutableManifest",
    protocols: Optional[List[Any]],
) -> Optional[List[List[ProtocolStepInput]]]:
    if not protocols:
        return None

    def _get_p_idx(keys: List[str]) -> int:
        for k in keys:
            if k in manifest.layout.param_offsets:
                return manifest.layout.param_offsets[k][0]
        return 0

    p_idx_mode = _get_p_idx(["_term_mode", "mode"])
    p_idx_i = _get_p_idx(["_term_i_target", "i_target", "i_app"])
    p_idx_v = _get_p_idx(["_term_v_target", "v_target"])

    protocol_payloads: List[List[ProtocolStepInput]] = []
    for prot in protocols:
        if prot is None:
            protocol_payloads.append([])
            continue
        payload: List[ProtocolStepInput] = []
        for step in prot.steps:
            step_type = {"CC": 0, "CV": 1, "Rest": 2}.get(type(step).__name__, 0)
            target_val = getattr(step, "rate", getattr(step, "voltage", 0.0))
            time_limit = getattr(step, "time", float("inf"))

            cond = getattr(step, "until", None)
            trig_info = TriggerInput(False, 0, 1, False, 0, 0.0)

            if cond:
                var_name, op_str, t_val = cond._compiled_logic
                is_obs = False
                if var_name in manifest.layout.state_offsets:
                    idx, size = manifest.layout.state_offsets[var_name]
                elif var_name in manifest.layout.obs_offsets:
                    idx, size = manifest.layout.obs_offsets[var_name]
                    is_obs = True
                else:
                    raise ValueError(f"Trigger variable '{var_name}' not found.")

                op_code = {">": 1, "<": 2, ">=": 3, "<=": 4, "==": 5, "!=": 6}.get(op_str, 0)
                trig_info = TriggerInput(True, idx, size, is_obs, op_code, float(t_val))

            payload.append(
                ProtocolStepInput(step_type, target_val, time_limit, trig_info, p_idx_mode, p_idx_i, p_idx_v)
            )
        protocol_payloads.append(payload)
    return protocol_payloads
