"""
step_test_design.py

Deliverable: "Open-loop step-test analysis" (brief, Expectations/Deliverables).

Design rationale (documented, not just executed):
  - The reference dataset only probes 5 plateaus in a narrow band (30-65%).
  - Our own research step (see PRESENTATION notes / README) showed that a model
    identified only over that narrow band can look accurate in-sample while
    silently mismatching the true process once the controller -- chasing the
    brief's "maximize production" objective -- pushes the choke toward higher
    openings never visited during identification.
  - So this step test deliberately spans nearly the full actuator range
    (10-90%), not just the reference band, specifically to reduce (it cannot
    eliminate) that extrapolation risk before the controller ever runs closed
    loop.
  - Each plateau is held for 18 hours (~3x the ~6h lag time visible in the
    reference dataset) so the well is within ~95% of its new steady state
    before the next step, giving clean steady-state points for identification
    AND a clean transient for time-constant estimation.
  - Caveat we are explicit about in the presentation: on a real well, staging
    a step test this close to the safe-operating boundary would normally be
    done incrementally, watching margin at each step, not pre-scheduled
    open-loop exactly like this. That operational caution is itself part of
    why the high-u region tends to stay under-sampled in practice -- which is
    precisely the condition our controller's back-off logic is designed for.
"""
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd

from well_choke_simulator import WellChokeSimulator


PLATEAUS_PCT = [10, 20, 30, 40, 50, 60, 70, 80, 90]
HOLD_HOURS = 18


def build_schedule():
    return [(HOLD_HOURS, u) for u in PLATEAUS_PCT]


def run_step_test(seed: int = 101, out_csv: str = None) -> pd.DataFrame:
    sim = WellChokeSimulator(seed=seed)
    schedule = build_schedule()
    df = sim.step_test(schedule, u0=PLATEAUS_PCT[0], seed=seed)
    if out_csv:
        df.to_csv(out_csv, index=False)
    return df


def plot_step_test(df: pd.DataFrame, fname: str):
    fig, axes = plt.subplots(5, 1, figsize=(10, 13), sharex=True)
    axes[0].plot(df['Time_hr'], df['Choke_pct'], color='#1f77b4')
    axes[0].set_ylabel('Choke (%)')
    axes[0].set_title('Open-loop step test (10-90% choke, 18 h holds)')

    axes[1].plot(df['Time_hr'], df['OilRate_bbl_hr'], color='#2ca02c')
    axes[1].set_ylabel('Oil rate\n(bbl/hr)')

    axes[2].plot(df['Time_hr'], df['WHP_psi'], color='#d62728')
    axes[2].axhline(150, color='k', ls='--', lw=0.8)
    axes[2].set_ylabel('WHP (psi)')

    axes[3].plot(df['Time_hr'], df['FLP_psi'], color='#9467bd')
    axes[3].axhline(100, color='k', ls='--', lw=0.8)
    axes[3].set_ylabel('FLP (psi)')

    axes[4].plot(df['Time_hr'], df['BHP_psi'], color='#8c564b')
    axes[4].axhline(2500, color='k', ls='--', lw=0.8)
    axes[4].set_ylabel('BHP (psi)')
    axes[4].set_xlabel('Time (hr)')

    for ax in axes:
        ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fname, dpi=140)
    print(f'Saved {fname}')


if __name__ == '__main__':
    df = run_step_test(out_csv='../outputs/step_test_data.csv')
    plot_step_test(df, '../outputs/plot_step_test.png')
    print(df.groupby('Choke_pct').tail(1)[
        ['Time_hr', 'Choke_pct', 'OilRate_bbl_hr', 'WHP_psi', 'FLP_psi', 'BHP_psi']
    ])
