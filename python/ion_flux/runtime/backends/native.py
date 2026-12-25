from typing import List, Dict, Any, Tuple

from ion_flux.runtime.backends.ffi_types import (
    CprInput,
    ModelSpecInput,
    SolverOptionsInput,
    serialize_protocols as _serialize_protocols,
)

try:
    from ion_flux._core import solve_native
    RUST_FFI_AVAILABLE = True
except ModuleNotFoundError:
    RUST_FFI_AVAILABLE = False


class NativeBackend:
    def __init__(self, ctx: Dict[str, Any]):
        self.ctx = ctx

    def execute(self) -> List[Tuple]:
        manifest = self.ctx["manifest"]
        model_spec = ModelSpecInput.from_manifest(
            manifest,
            self.ctx["y0"],
            self.ctx["ydot0"],
            m_list=self.ctx["m_list"],
        )
        cpr = CprInput.from_cache(manifest.cpr_cache)
        options = SolverOptionsInput(
            record_tape=self.ctx["record_tape"],
            record_trace=self.ctx["record_trace"],
            rel_tol=self.ctx["rel_tol"],
            abs_tol=self.ctx["abs_tol"],
            max_newton_iters=self.ctx["max_newton_iters"],
            max_workers=self.ctx["max_workers"],
            spatial_threads=self.ctx["spatial_threads"],
            show_progress=self.ctx["show_progress"],
            v_idx=self.ctx["v_idx"],
        )
        return solve_native(
            manifest.lib_path,
            model_spec,
            self.ctx["p_batch"],
            self.ctx["t_eval"].tolist(),
            cpr,
            self.ctx["protocol_payloads"],
            options,
        )
