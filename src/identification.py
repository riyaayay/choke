"""
identification.py

Deliverable: "Dynamic model identification" (brief, Expectations/Deliverables).

Design choice (documented):
  We fit a quadratic steady-state map per output, Y_ss(u) = a + b*u + c*u^2,
  from the plateau tails of the step test, plus a single first-order lag time
  constant tau shared across outputs (identified from the transient shape).
  This is deliberately the simplest structure that is NOT visibly under-fit
  on the step-test data (see model_fit diagnostic below) -- a linear fit
  under-fits the curvature that is already visible within the *tested* range,
  which is a stronger and more honest reason to reject it than "a quadratic
  happens to match the internal simulator", something we cannot know and do
  not assume.

  What identification alone cannot fix, and what this script explicitly
  quantifies instead of hiding:
    1. RESIDUAL uncertainty: even within the tested range, the fit has
       nonzero error (process noise, finite settling time). We compute the
       per-output residual std and carry it forward as sigma_id.
    2. EXTRAPOLATION risk: the tested range is [10, 90] %. Any candidate
       choke opening the controller considers *outside* that interval (or
       near its edge, close to the 5%/step ramp horizon) is not something
       the model has been validated against, no matter how good the in-range
       fit looks. We expose a simple extrapolation_distance(u) helper the
       controller uses to scale its safety margin -- this is the concrete,
       adapted implementation of the back-off / constraint-tightening idea
       from the robust-MPC literature (Gracia et al. 2026; Shen et al. 2019),
       sized here from identification residuals + tested-range distance
       rather than from a full stochastic/robust optimization formulation,
       to stay within the brief's "brute-force acceptable" scope.
"""
from __future__ import annotations

import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from step_test_design import run_step_test, PLATEAUS_PCT


OUTPUTS = ['OilRate_bbl_hr', 'WHP_psi', 'FLP_psi', 'BHP_psi']
TESTED_U_MIN, TESTED_U_MAX = min(PLATEAUS_PCT), max(PLATEAUS_PCT)


def extract_plateau_steady_states(df: pd.DataFrame, plateaus=PLATEAUS_PCT,
                                   tail_hours: float = 5.0) -> pd.DataFrame:
    """Average the last `tail_hours` of each plateau as the steady-state estimate."""
    rows = []
    for u in plateaus:
        seg = df[df['Choke_pct'] == float(u)]
        if seg.empty:
            continue
        tmax = seg['Time_hr'].max()
        tail = seg[seg['Time_hr'] >= tmax - tail_hours + 1]
        row = {'Choke_pct': u}
        for out in OUTPUTS:
            row[out] = tail[out].mean()
            row[out + '_std'] = tail[out].std()
        rows.append(row)
    return pd.DataFrame(rows)


def fit_quadratic(u: np.ndarray, y: np.ndarray) -> np.ndarray:
    A = np.vstack([np.ones_like(u), u, u ** 2]).T
    coef, *_ = np.linalg.lstsq(A, y, rcond=None)
    return coef  # [a, b, c]


def predict_quadratic(coef, u):
    a, b, c = coef
    return a + b * u + c * u ** 2


class IdentifiedModel:
    """
    Simplified dynamic model: quadratic steady-state gain per output + a shared
    first-order lag tau. Exposes predict_trajectory() for MPC rollouts and
    extrapolation_distance()/sigma_id for the uncertainty-aware back-off.
    """

    def __init__(self, coefs: dict, tau_hr: float, sigma_id: dict,
                 u_range=(TESTED_U_MIN, TESTED_U_MAX)):
        self.coefs = coefs          # {output: [a,b,c]}
        self.tau = tau_hr
        self.sigma_id = sigma_id    # {output: residual std from identification}
        self.u_min, self.u_max = u_range

    def steady_state(self, u: float) -> dict:
        u = float(np.clip(u, 0, 100))
        return {out: predict_quadratic(self.coefs[out], u) for out in OUTPUTS}

    def extrapolation_distance(self, u: float) -> float:
        """0 inside the tested range; grows linearly with %-points beyond it."""
        if u < self.u_min:
            return self.u_min - u
        if u > self.u_max:
            return u - self.u_max
        return 0.0

    def predict_trajectory(self, u0_state: dict, u_sequence: list) -> list:
        """
        Roll the identified model forward under a first-order lag for a
        sequence of *already-ramp-limited* choke commands. Returns a list of
        predicted state dicts, one per step (same outputs as the simulator).
        """
        state = dict(u0_state)
        alpha = 1.0 - np.exp(-1.0 / self.tau)  # Ts = 1 hr
        preds = []
        for u in u_sequence:
            target = self.steady_state(u)
            state = {out: state[out] + alpha * (target[out] - state[out]) for out in OUTPUTS}
            preds.append(dict(state))
        return preds

    def to_json(self, path):
        payload = dict(coefs={k: list(v) for k, v in self.coefs.items()},
                        tau=self.tau, sigma_id=self.sigma_id,
                        u_min=self.u_min, u_max=self.u_max)
        with open(path, 'w') as f:
            json.dump(payload, f, indent=2)


def identify_tau(df: pd.DataFrame, ss_table: pd.DataFrame) -> float:
    """
    Identify a single shared first-order lag time constant by least-squares
    fit of ln(|y(t) - y_ss| / |y0 - y_ss|) = -t/tau over each clean transient
    segment (using WHP, the least noisy pressure signal, pooled across steps).
    """
    ln_ratios, ts = [], []
    plateaus = sorted(df['Choke_pct'].unique())
    ss_map = ss_table.set_index('Choke_pct')['WHP_psi'].to_dict()
    for i in range(1, len(plateaus)):
        u_prev, u_new = plateaus[i - 1], plateaus[i]
        seg = df[df['Choke_pct'] == u_new].copy()
        if seg.empty or u_new not in ss_map:
            continue
        seg['t_rel'] = seg['Time_hr'] - seg['Time_hr'].min()
        y0 = df[df['Choke_pct'] == u_prev]['WHP_psi'].iloc[-1]
        y_ss = ss_map[u_new]
        denom = (y0 - y_ss)
        if abs(denom) < 1e-6:
            continue
        for _, r in seg.iterrows():
            ratio = (r['WHP_psi'] - y_ss) / denom
            if ratio > 0.02:  # avoid log of near-zero / noise-flipped-sign points
                ln_ratios.append(np.log(ratio))
                ts.append(r['t_rel'])
    ts = np.array(ts)
    ln_ratios = np.array(ln_ratios)
    # ln_ratio = -t/tau  =>  slope = -1/tau
    A = np.vstack([ts, np.ones_like(ts)]).T
    slope, intercept = np.linalg.lstsq(A, ln_ratios, rcond=None)[0]
    tau = -1.0 / slope
    return float(np.clip(tau, 1.0, 20.0))


def fit_model(df: pd.DataFrame) -> tuple[IdentifiedModel, pd.DataFrame, dict]:
    ss_table = extract_plateau_steady_states(df)
    u = ss_table['Choke_pct'].values.astype(float)

    coefs, sigma_id, diag_rows = {}, {}, []
    for out in OUTPUTS:
        y = ss_table[out].values
        coef = fit_quadratic(u, y)
        pred = predict_quadratic(coef, u)
        resid = y - pred
        coefs[out] = coef
        sigma_id[out] = float(np.std(resid))
        for uu, yy, pp, rr in zip(u, y, pred, resid):
            diag_rows.append(dict(output=out, Choke_pct=uu, y_true=yy, y_fit=pp, resid=rr))

    tau = identify_tau(df, ss_table)
    model = IdentifiedModel(coefs, tau, sigma_id)
    diag = pd.DataFrame(diag_rows)
    return model, ss_table, diag


def plot_fit(ss_table: pd.DataFrame, model: IdentifiedModel, fname: str):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
    u_grid = np.linspace(0, 100, 200)
    labels = {'WHP_psi': 'WHP (psi)', 'FLP_psi': 'FLP (psi)', 'BHP_psi': 'BHP (psi)'}
    for ax, out in zip(axes, ['WHP_psi', 'FLP_psi', 'BHP_psi']):
        ax.scatter(ss_table['Choke_pct'], ss_table[out], color='k', zorder=3,
                   label='step-test steady states')
        ax.plot(u_grid, [predict_quadratic(model.coefs[out], uu) for uu in u_grid],
               color='#1f77b4', label='identified quadratic fit')
        ax.axvspan(0, model.u_min, color='red', alpha=0.06)
        ax.axvspan(model.u_max, 100, color='red', alpha=0.06)
        ax.set_xlabel('Choke (%)')
        ax.set_ylabel(labels[out])
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    axes[0].set_title('Shaded = never tested; back-off grows here')
    fig.tight_layout()
    fig.savefig(fname, dpi=140)
    print(f'Saved {fname}')


if __name__ == '__main__':
    df = run_step_test(seed=101)
    model, ss_table, diag = fit_model(df)
    print('Identified tau (hr):', round(model.tau, 2))
    print('Residual std (sigma_id) per output:')
    for k, v in model.sigma_id.items():
        print(f'  {k}: {v:.3f}')
    plot_fit(ss_table, model, '../outputs/plot_model_fit.png')
    model.to_json('../outputs/identified_model.json')
    diag.to_csv('../outputs/identification_diagnostics.csv', index=False)
