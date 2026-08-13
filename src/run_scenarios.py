"""
run_scenarios.py

Deliverable: "Results for all three scenarios" + the required plot set
(Target Oil Rate, Actual Oil Rate, WHP, FLP, BHP, Choke Position) for each.

Replaces demo_scenarios.py's placeholder proportional controller with the
submitted RobustMPCController (brute-force MPC + uncertainty-aware
constraint back-off), built from the model identified in identification.py.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

from well_choke_simulator import WellChokeSimulator, OperatingEnvelope
from identification import run_step_test, fit_model
from controller import RobustMPCController


def plot_scenario(df: pd.DataFrame, title: str, fname: str):
    fig, axes = plt.subplots(6, 1, figsize=(9, 14), sharex=True)

    axes[0].plot(df['Time_hr'], df['Target_OilRate_bbl_hr'], 'k--')
    axes[0].set_ylabel('Target Oil Rate\n(bbl/hr)')

    axes[1].plot(df['Time_hr'], df['OilRate_bbl_hr'], color='#2ca02c')
    axes[1].set_ylabel('Actual Oil Rate\n(bbl/hr)')

    axes[2].plot(df['Time_hr'], df['WHP_psi'], color='#d62728')
    axes[2].axhline(150, color='k', ls=':', lw=0.8, label='limit')
    axes[2].set_ylabel('WHP (psi)')
    axes[2].legend(fontsize=7, loc='lower right')

    axes[3].plot(df['Time_hr'], df['FLP_psi'], color='#9467bd')
    axes[3].axhline(100, color='k', ls=':', lw=0.8)
    axes[3].set_ylabel('FLP (psi)')

    axes[4].plot(df['Time_hr'], df['BHP_psi'], color='#8c564b')
    axes[4].axhline(2500, color='k', ls=':', lw=0.8)
    axes[4].set_ylabel('BHP (psi)')

    axes[5].plot(df['Time_hr'], df['Choke_pct'], color='#1f77b4')
    axes[5].set_ylabel('Choke Position\n(%)')
    axes[5].set_xlabel('Time (hr)')

    for ax in axes:
        ax.grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(fname, dpi=140)
    print(f'Saved {fname}')


def check_safety(df: pd.DataFrame, env: OperatingEnvelope, label: str):
    breaches = 0
    for _, row in df.iterrows():
        v = env.violations(row['WHP_psi'], row['FLP_psi'], row['BHP_psi'])
        if v:
            breaches += 1
    print(f'{label}: {breaches}/{len(df)} measured rows outside envelope')
    return breaches


if __name__ == '__main__':
    df_step = run_step_test(seed=1010)
    model, ss_table, diag = fit_model(df_step)
    env = OperatingEnvelope()

    results = {}

    # ---- Scenario A: Startup to target -------------------------------- #
    ctrl_a = RobustMPCController(model)
    sim_a = WellChokeSimulator(seed=40)
    df_a = sim_a.run_closed_loop(ctrl_a, n_steps=60, u0=5.0,
                                  target_fn=lambda t: 120.0, seed=11)
    plot_scenario(df_a, 'Scenario A: Startup to Target (120 bbl/hr)', '../outputs/scenario_A.png')
    check_safety(df_a, env, 'Scenario A')
    results['A'] = (df_a, ctrl_a)

    # ---- Scenario B: Target tracking (brief's example: 100 -> 150) ---- #
    ctrl_b = RobustMPCController(model)
    sim_b = WellChokeSimulator(seed=120)
    df_b = sim_b.run_closed_loop(ctrl_b, n_steps=80, u0=30.0,
                                  target_fn=lambda t: 100.0 if t < 20 else 180.0, seed=120)
    plot_scenario(df_b, 'Scenario B: Target Tracking (100 -> 150 bbl/hr)', '../outputs/scenario_B.png')
    check_safety(df_b, env, 'Scenario B')
    results['B'] = (df_b, ctrl_b)

    # ---- Scenario C: Infeasible target --------------------------------- #
    ctrl_c = RobustMPCController(model)
    sim_c = WellChokeSimulator(seed=131)
    df_c = sim_c.run_closed_loop(ctrl_c, n_steps=60, u0=30.0,
                                  target_fn=lambda t: 400.0, seed=135)
    plot_scenario(df_c, 'Scenario C: Infeasible Target (400 bbl/hr requested)', '../outputs/scenario_C.png')
    check_safety(df_c, env, 'Scenario C')
    results['C'] = (df_c, ctrl_c)

    print()
    for name, (df, ctrl) in results.items():
        last = df.iloc[-1]
        n_extrap = sum(1 for d in ctrl.decision_log if d['extrapolating'])
        n_rejected = sum(d['rejected'] for d in ctrl.decision_log)
        print(f"Scenario {name}: final choke={last['Choke_pct']:.1f}%, "
              f"Q={last['OilRate_bbl_hr']:.1f} bbl/hr (target {last['Target_OilRate_bbl_hr']:.0f}), "
              f"WHP={last['WHP_psi']:.1f}, FLP={last['FLP_psi']:.1f}, BHP={last['BHP_psi']:.1f}, "
              f"steps extrapolating={n_extrap}, candidates rejected(total)={n_rejected}")
