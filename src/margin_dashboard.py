"""
margin_dashboard.py

Step 4 addition (brief allows "a small number of well-justified, non-gimmicky
additions... e.g. a constraint-margin dashboard"). Built directly from the
RobustMPCController's own decision_log -- no separate bookkeeping -- so it's
a real reflection of what the controller did and why, usable by an operator
reviewing a run after the fact ("why did it stop climbing at 94.5%?").
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

from well_choke_simulator import WellChokeSimulator, OperatingEnvelope
from identification import run_step_test, fit_model
from controller import RobustMPCController


def build_dashboard(decision_log, fname, title):
    df = pd.DataFrame(decision_log)
    fig, axes = plt.subplots(3, 1, figsize=(9, 8), sharex=True)

    axes[0].plot(df['t'], df['u_cmd'], color='#1f77b4', label='choke command')
    axes[0].plot(df['t'], df['u_prev'], color='#1f77b4', alpha=0.3, ls='--', label='prior choke')
    axes[0].set_ylabel('Choke (%)')
    axes[0].legend(fontsize=7)

    axes[1].fill_between(df['t'], 0, df['extrap_pct_beyond'], step='pre',
                          color='#d62728', alpha=0.5)
    axes[1].set_ylabel('%-pts beyond\nvalidated range')
    axes[1].set_title('Extrapolation exposure (drives back-off margin)', fontsize=9)

    axes[2].bar(df['t'], df['rejected'], color='#7f7f7f', width=0.8)
    axes[2].set_ylabel('Candidates rejected\n(of grid)')
    axes[2].set_xlabel('Time (hr)')
    axes[2].set_title('Constraint screening activity', fontsize=9)

    for ax in axes:
        ax.grid(alpha=0.3)
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(fname, dpi=140)
    print(f'Saved {fname}')


if __name__ == '__main__':
    df_step = run_step_test(seed=101)
    model, ss_table, diag = fit_model(df_step)
    env = OperatingEnvelope()

    ctrl = RobustMPCController(model)
    sim = WellChokeSimulator(seed=13)
    df_c = sim.run_closed_loop(ctrl, n_steps=60, u0=30.0, target_fn=lambda t: 400.0, seed=13)

    build_dashboard(ctrl.decision_log, '../outputs/plot_margin_dashboard.png',
                     'Constraint-Margin Dashboard -- Scenario C (Infeasible Target)')

    print('\nExample operator-facing explanation strings (last 3 steps):')
    for d in ctrl.decision_log[-3:]:
        print(f"  t={d['t']:.0f}h: {d['reason']}")
