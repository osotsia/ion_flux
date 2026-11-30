"""
8_batch_execution.py
====================
Batch execution and 1:1 protocol mapping demo via Rayon thread-pooling.
Distributes full-order DFN solves across vCPUs without Python GIL contention.
"""

import os
import sys
from typing import List, Dict, Tuple, Any
import matplotlib.pyplot as plt

MODELS_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "models"))
if MODELS_DIR not in sys.path:
    sys.path.insert(0, MODELS_DIR)

import ion_flux as fx
from ion_flux.protocols import Sequence, CC, Rest
from Chen2020_DFN import Chen2020_DFN  # type: ignore


# ==============================================================================
# Batch Payload Preparation
# ==============================================================================

def prepare_batch_payloads(
    engine: fx.Engine,
    c_rates: List[float],
    base_D_s_n: float
) -> Tuple[List[Dict[str, float]], List[Sequence]]:
    """Generates the parameter and protocol payloads for each battery in the batch."""
    param_payloads = []
    protocol_payloads = []

    for c in c_rates:
        # 1. Perturb the parameters per battery
        # (e.g., simulating degraded diffusion coefficients at higher rates)
        degraded_D = base_D_s_n * (1.0 - 0.1 * c)
        param_payloads.append({"D_s_n": degraded_D})
        
        # 2. Assign a completely unique protocol sequence per battery
        # They will all stop dynamically based on their individual voltage triggers
        prot = Sequence([
            CC(rate=5.0 * c, until=engine.model.V_cell <= 2.5, time=10000),
            Rest(time=1800)
        ])
        protocol_payloads.append(prot)

    return param_payloads, protocol_payloads


# ==============================================================================
# Visualization
# ==============================================================================

def plot_results(c_rates: List[float], results: List[Any]) -> None:
    """Renders voltage vs. time and capacity diagnostic dashboards for the batch."""
    print("\nBatch execution complete. Generating plots...")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))
    fig.suptitle("Chen2020 DFN: Batch Execution with Unique Protocols", fontsize=15, fontweight="bold")
    
    colors = ["tab:blue", "tab:orange", "tab:green", "tab:red"]
    
    for c_rate, res, color in zip(c_rates, results, colors):
        t_hours = res["Time [s]"].data / 3600.0
        v_cell = res["V_cell"].data
        i_app = res["i_app"].data
        
        # Mask to cleanly plot capacity (only during active discharge)
        discharge_mask = i_app > 0.1
        capacity_ah = (res["Time [s]"].data[discharge_mask] * (5.0 * c_rate)) / 3600.0
        
        # Left Plot: Voltage vs Time (Shows the CC + Rest sequence)
        ax1.plot(t_hours, v_cell, label=f"{c_rate}C Discharge", color=color, linewidth=2)
        
        # Right Plot: Voltage vs Capacity
        ax2.plot(capacity_ah, v_cell[discharge_mask], label=f"{c_rate}C", color=color, linewidth=2)

    ax1.set_title("Terminal Voltage vs. Time", fontsize=12)
    ax1.set_xlabel("Time [hours]", fontsize=11)
    ax1.set_ylabel("Voltage [V]", fontsize=11)
    ax1.grid(True, linestyle="--", alpha=0.6)
    ax1.legend(loc="best")

    ax2.set_title("Terminal Voltage vs. Capacity", fontsize=12)
    ax2.set_xlabel("Discharge Capacity [Ah]", fontsize=11)
    ax2.set_ylabel("Voltage [V]", fontsize=11)
    ax2.grid(True, linestyle="--", alpha=0.6)
    ax2.legend(loc="best")

    plt.tight_layout()
    plt.show()


# ==============================================================================
# Main Orchestration
# ==============================================================================

def main() -> None:
    print("Compiling Chen2020_DFN to Native C++ Binary...")
    # Bypassing Python overhead; translating AST -> C++ -> LLVM -> Rust FFI
    engine = fx.Engine(model=Chen2020_DFN(), target="cpu:serial")

    # Define a test matrix of varying C-rates
    # 1C for the LG M50 cell is roughly 5.0A
    c_rates = [0.5, 1.0, 1.5, 2.0]
    base_D_s_n = 3.3e-14
    
    param_payloads, protocol_payloads = prepare_batch_payloads(engine, c_rates, base_D_s_n)
    
    print(f"\nExecuting {len(param_payloads)} independent models concurrently...")
    print("Dropping into Rust Rayon thread-pool (Bypassing Python GIL).")
    
    results = engine.solve_batch(
        parameters=param_payloads,
        protocols=protocol_payloads,
        max_workers=os.cpu_count(),
        show_progress=True
    )
    
    plot_results(c_rates, results)


if __name__ == "__main__":
    main()