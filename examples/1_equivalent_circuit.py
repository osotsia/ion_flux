"""
1_equivalent_circuit.py
=======================
0D Equivalent Circuit Model with lumped thermal dynamics and entropic heating.
Replicates the physics embedded in PyBaMM's Thevenin() model.
"""

from typing import Any
import matplotlib.pyplot as plt

import ion_flux as fx
from ion_flux.protocols import Sequence, CC


# ==============================================================================
# Model Definition
# ==============================================================================

class ThermoCoupledECM(fx.PDE):
    """
    0D Equivalent Circuit Model with lumped thermal dynamics and entropic heating.
    Directly replicates the physics embedded in PyBaMM's Thevenin() model.
    """
    soc = fx.State(name="soc")
    v_rc = fx.State(name="v_rc")
    T_cell = fx.State(name="T_cell")
    T_jig = fx.State(name="T_jig")
    V_cell = fx.State(domain=None, name="V_cell")
    i_app = fx.State(domain=None, name="i_app")

    terminal = fx.Terminal(current=i_app, voltage=V_cell)

    # Electrical Parameters (Mapped to a 100Ah cell)
    Q = fx.Parameter(default=100.0)      # Capacity [Ah]
    R0 = fx.Parameter(default=0.001)     # Ohmic resistance [Ohm]
    R1 = fx.Parameter(default=0.001)     # RC resistance [Ohm]
    tau = fx.Parameter(default=100.0)    # RC time constant [s]

    # Thermal Parameters
    cth_cell = fx.Parameter(default=3500.0)   # Cell heat capacity [J/K]
    cth_jig = fx.Parameter(default=15000.0)   # Jig heat capacity [J/K]
    k_cell_jig = fx.Parameter(default=2.5)    # Convection coefficient (Cell to Jig) [W/K]
    k_jig_air = fx.Parameter(default=1.5)     # Convection coefficient (Jig to Ambient) [W/K]
    T_amb = fx.Parameter(default=25.0)        # Ambient temperature [degC]

    def math(self):
        # Empirical OCV and Entropic Change (dU/dT) approximations
        ocv = 3.4 + 0.6 * self.soc - 0.1 * fx.exp(-30.0 * self.soc)
        dUdT = -0.00015 + 0.001 * fx.exp(-20.0 * self.soc)
        
        # Heat Generation
        Q_irr = (self.i_app ** 2) * self.R0 + self.i_app * self.v_rc
        Q_rev = -self.i_app * (self.T_cell + 273.15) * dUdT
        
        # Newton Cooling
        Q_cell_cool = -self.k_cell_jig * (self.T_cell - self.T_jig)
        Q_jig_cool = -self.k_jig_air * (self.T_jig - self.T_amb)

        # ---------------------------------------------------------------------
        # Explicit Equation Targeting
        # ---------------------------------------------------------------------
        return {
            "equations": {
                # --- Core electrical ODEs ---
                self.soc: fx.dt(self.soc) == -self.i_app / (self.Q * 3600.0),
                self.v_rc: fx.dt(self.v_rc) == (self.i_app * self.R1 - self.v_rc) / self.tau,
                
                # --- Thermal ODEs ---
                self.T_cell: fx.dt(self.T_cell) == (Q_irr + Q_rev + Q_cell_cool) / self.cth_cell,
                self.T_jig: fx.dt(self.T_jig) == (Q_jig_cool - Q_cell_cool) / self.cth_jig,
                
                # --- Algebraic Terminal Constraint ---
                self.V_cell: self.V_cell == ocv - self.v_rc - self.i_app * self.R0
            },
            "boundaries": {},
            "initial_conditions": {
                self.soc: 0.5,
                self.v_rc: 0.0,
                self.T_cell: 25.0,
                self.T_jig: 25.0,
                self.V_cell: 3.65,
                self.i_app: 0.0
            }
        }

# ==============================================================================
# Visualization
# ==============================================================================

def plot_results(res: Any) -> None:
    """Renders terminal electrical and lumped thermal trajectories."""
    t_hours = res["Time [s]"].data / 3600.0
    fig, axs = plt.subplots(2, 2, figsize=(12, 8))
    fig.suptitle("Thermo-Coupled Equivalent Circuit Model (100A Discharge)", fontsize=14, fontweight="bold")

    axs[0, 0].plot(t_hours, res["V_cell"].data, linewidth=2)
    axs[0, 0].set(ylabel="Voltage [V]", title="Terminal Voltage")

    axs[0, 1].plot(t_hours, res["i_app"].data, color="tab:orange", linewidth=2)
    axs[0, 1].set(ylabel="Current [A]", title="Applied Current")

    axs[1, 0].plot(t_hours, res["soc"].data, color="tab:green", linewidth=2)
    axs[1, 0].set(xlabel="Time [h]", ylabel="State of Charge", title="Cell SOC")

    axs[1, 1].plot(t_hours, res["T_cell"].data, label="Cell Core", linewidth=2)
    axs[1, 1].plot(t_hours, res["T_jig"].data, label="Jig/Casing", linestyle="--", linewidth=2)
    axs[1, 1].set(xlabel="Time [h]", ylabel="Temperature [°C]", title="Thermal Dynamics")

    for ax in axs.flat:
        ax.grid(True, linestyle="--", alpha=0.6)
        if ax.get_legend_handles_labels()[1]:
            ax.legend(loc="best")

    plt.tight_layout()
    plt.show()


# ==============================================================================
# Main Orchestration
# ==============================================================================

def main() -> None:
    model = ThermoCoupledECM()
    engine = fx.Engine(model=model, target="cpu:serial", solver_backend="native")

    # Matching PyBaMM's 100A discharge profile
    protocol = Sequence([
        CC(rate=100.0, until=model.V_cell <= 3.2, time=3600)
    ])

    print("Executing Thermo-Coupled ECM protocol...")
    res = engine.solve(protocol=protocol)

    plot_results(res)


if __name__ == "__main__":
    main()