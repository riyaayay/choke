"""
demo_scenarios.py

Optional demo showing the simulator being driven in CLOSED LOOP for the three
scenarios named in the brief (Startup-to-Target, Target Tracking, Infeasible
Target). This is only to prove the simulator's step / constraint-checking
interface works end-to-end -- the controller here is a simple constraint-aware
proportional controller, NOT the predictive/MPC-style controller the hackathon
actually asks students to design and submit.
"""

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from well_choke_simulator import WellChokeSimulator, OperatingEnvelope


def simple_controller(row, target_Q, env: OperatingEnvelope, kp: float = 0.6):
    """
    Minimal proportional controller (placeholder only):
      - moves the choke toward the target oil rate,
      - backs the choke off if any active constraint (WHP/FLP/BHP) is violated,
      - relies on WellChokeSimulator.step() to enforce the +/-5%/step ramp
        limit and the [0, 100] % choke range.
    """
    error = target_Q - row['OilRate_bbl_hr']
    u_cmd = row['Choke_pct'] + kp * (error / 10.0)  # crude proportional gain

    violations = env.violations(row['WHP_psi'], row['FLP_psi'], row['BHP_psi'])
    if violations:
        u_cmd = row['Choke_pct'] - env.max_ramp_pct  # back off on any constraint breach

    return float(np.clip(u_cmd, env.u_min, env.u_max))


def plot_run(df, title, fname):
    fig, axes = plt.subplots(5, 1, figsize=(9, 12), sharex=True)
    axes[0].plot(df['Time_hr'], df['Choke_pct'])
    axes[0].set_ylabel('Choke (%)')

    axes[1].plot(df['Time_hr'], df['OilRate_bbl_hr'], label='Actual')
    if 'Target_OilRate_bbl_hr' in df:
        axes[1].plot(df['Time_hr'], df['Target_OilRate_bbl_hr'], 'k--', label='Target')
    axes[1].set_ylabel('Oil rate (bbl/hr)')
    axes[1].legend()

    axes[2].plot(df['Time_hr'], df['WHP_psi'])
    axes[2].set_ylabel('WHP (psi)')

    axes[3].plot(df['Time_hr'], df['FLP_psi'])
    axes[3].set_ylabel('FLP (psi)')

    axes[4].plot(df['Time_hr'], df['BHP_psi'])
    axes[4].set_ylabel('BHP (psi)')
    axes[4].set_xlabel('Time (hr)')

    for ax in axes:
        ax.grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(fname, dpi=140)
    print(f"Saved {fname}")


if __name__ == '__main__':
    # ---- Scenario A: Startup to target -------------------------------- #
    sim = WellChokeSimulator(seed=1)
    df_a = sim.run_closed_loop(simple_controller, n_steps=60, u0=5.0,
                                target_fn=lambda t: 120.0, seed=1)
    plot_run(df_a, 'Scenario A: Startup to target (120 bbl/hr)', 'scenario_A.png')

    # ---- Scenario B: Target tracking (step change mid-run) ------------- #
    sim = WellChokeSimulator(seed=2)
    df_b = sim.run_closed_loop(simple_controller, n_steps=80, u0=30.0,
                                target_fn=lambda t: 100.0 if t < 40 else 150.0, seed=2)
    plot_run(df_b, 'Scenario B: Target tracking (100 -> 150 bbl/hr)', 'scenario_B.png')

    # ---- Scenario C: Infeasible target ---------------------------------- #
    # Ask for an oil rate far beyond what the well can deliver without
    # breaching a constraint -- the controller should back off and the well
    # should settle at the highest SAFE achievable rate.
    sim = WellChokeSimulator(seed=3)
    df_c = sim.run_closed_loop(simple_controller, n_steps=60, u0=30.0,
                                target_fn=lambda t: 400.0, seed=3)
    plot_run(df_c, 'Scenario C: Infeasible target (400 bbl/hr requested)', 'scenario_C.png')

    for name, df in [('A', df_a), ('B', df_b), ('C', df_c)]:
        last = df.iloc[-1]
        print(f"Scenario {name}: final choke={last['Choke_pct']:.1f}%, "
              f"Q={last['OilRate_bbl_hr']:.1f} bbl/hr, "
              f"WHP={last['WHP_psi']:.1f}, FLP={last['FLP_psi']:.1f}, BHP={last['BHP_psi']:.1f}")
