"""
4_swelling_spm.py
=================
Single Particle Model with physical particle swelling.
Validates Arbitrary Lagrangian-Eulerian (ALE) kinematics and moving boundaries.
"""

from typing import Any
import matplotlib.pyplot as plt

import ion_flux as fx
from ion_flux.protocols import Sequence, CC, Rest


# ==============================================================================
# Model Definition
# ==============================================================================

class SwellingSPM(fx.PDE):
    """
    Single Particle Model with physical particle swelling.
    Validates Arbitrary Lagrangian-Eulerian (ALE) kinematics and moving boundaries (Stefan problems).
    Replaces PyBaMM's pybamm.lithium_ion.SPM({"particle mechanics": "swelling only"}).
    """
    r_p = fx.Domain(bounds=(0, 10e-6), resolution=20, coord_sys="spherical", name="r_p")

    c_s_p = fx.State(domain=r_p, name="c_s_p")
    R_particle = fx.State(name="R_particle")
    V_cell = fx.State(name="V_cell")
    i_app = fx.State(name="i_app")

    terminal = fx.Terminal(current=i_app, voltage=V_cell)

    def math(self):
        Ds_p = 1e-14
        flux_p = -Ds_p * fx.grad(self.c_s_p, axis=self.r_p)
        c_surf_p = self.c_s_p.boundary("right", domain=self.r_p)

        j_flux = self.i_app / 96485.0
        
        # Swelling ODE proportional to internal state integral
        average_c = fx.integral(self.c_s_p, over=self.r_p)

        return {
            "equations": {
                # --- Particle PDEs ---
                self.c_s_p: fx.dt(self.c_s_p) == -fx.div(flux_p, axis=self.r_p),
                
                # --- Global ODEs & DAEs ---
                self.R_particle: fx.dt(self.R_particle) == 1e-12 * average_c,
                self.V_cell: self.V_cell == 4.2 - 0.0001 * c_surf_p - 0.05 * self.i_app
            },
            "boundaries": {
                # Dynamic moving boundary binding (Compiler automatically applies ALE grid convection)
                self.r_p: {"right": self.R_particle},
                
                flux_p: {"left": 0.0, "right": j_flux}
            },
            "initial_conditions": {
                self.c_s_p: 200.0,
                self.R_particle: 10e-6,
                self.V_cell: 4.18,
                self.i_app: 0.0
            }
        }

# ==============================================================================
# Visualization
# ==============================================================================

def plot_results(res: Any) -> None:
    """Renders discharge voltage and dynamic particle radius swelling trajectories."""
    t_hours = res["Time [s]"].data / 3600.0
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle("SPM with Particle Swelling (Moving Boundary Kinematics)", fontsize=14, fontweight="bold")

    ax1.plot(t_hours, res["V_cell"].data, linewidth=2, color="tab:purple")
    ax1.set(xlabel="Time [h]", ylabel="Voltage [V]", title="Discharge Voltage")
    ax1.grid(True, linestyle="--", alpha=0.6)

    r_um = res["R_particle"].data * 1e6
    ax2.plot(t_hours, r_um, linewidth=2, color="tab:red")
    ax2.set(xlabel="Time [h]", ylabel="Particle Radius [µm]", title="Cathode Particle Physical Swelling")
    ax2.grid(True, linestyle="--", alpha=0.6)

    plt.tight_layout()
    plt.show()


# ==============================================================================
# Main Orchestration
# ==============================================================================

def main() -> None:
    model = SwellingSPM()
    engine = fx.Engine(model, target="cpu:serial")

    protocol = Sequence([
        CC(rate=10.0, until=model.V_cell <= 3.0, time=3600),
        Rest(time=600)
    ])

    print("Executing Swelling SPM protocol...")
    res = engine.solve(protocol=protocol)
    print(f"Simulation Complete. Final Voltage: {res['V_cell'].data[-1]:.3f} V")
    print(f"Final Particle Radius: {res['R_particle'].data[-1] * 1e6:.3f} um")

    plot_results(res)


if __name__ == "__main__":
    main()