"""
stress_test_illustrative.py

IMPORTANT FRAMING (read before the numbers below):
This script does NOT claim that Scenario A/B/C or the actual submission
envelope are ever violated -- they are not (see compare_naive_vs_robust.py:
with our own wide (10-90%) step test and a correctly-structured quadratic
model, the naive and robust controllers behave identically on the placeholder
envelope, because that envelope turned out to have enough headroom at full
open, and our identified model turned out to have the right structure).

What THIS script does instead is isolate and demonstrate the failure MODE in
a controlled way, using two deliberate, clearly-labeled substitutions for
what a real team could easily end up with under time pressure or a stricter
official envelope:

  1. IDENTIFICATION: a plain LINEAR steady-state fit using only the same
     narrow 30-65% band as the supplied reference dataset -- a defensible,
     ordinary choice under hackathon time pressure, not a strawman.
  2. ENVELOPE: WHP_min tightened from the placeholder 150 psi to 158 psi --
     illustrative only, meant to sit just above the TRUE full-open WHP
     (~156.5 psi) so the failure mode has somewhere to actually occur. This
     is not a claim about what the official (unknown) limits are.

Under those two conditions, we show what the literature (Park et al. 2020;
Gracia et al. 2026; Shen et al. 2019) predicts: a naive point-prediction
controller, trusting a locally-fit model outside its validated range, walks
straight past a constraint the true plant actually has -- while the
uncertainty-aware back-off, built from nothing more than that same flawed
model's own identification residuals and extrapolation distance, holds back
before it gets there.
"""
import numpy as np
import pandas as pd

from well_choke_simulator import WellChokeSimulator, OperatingEnvelope, WellProperties
from identification import IdentifiedModel, OUTPUTS, fit_quadratic, predict_quadratic
from controller import NaiveMPCController, RobustMPCController


NARROW_PLATEAUS = [30, 40, 45, 55, 65]  # matches the supplied reference dataset


def fit_linear_narrow_model() -> IdentifiedModel:
    wp = WellProperties()
    u = np.array(NARROW_PLATEAUS, dtype=float)
    coefs, sigma_id = {}, {}
    for out, idx in zip(OUTPUTS, range(4)):
        y = np.array([wp.steady_state(uu)[idx] for uu in u])
        A = np.vstack([np.ones_like(u), u]).T
        b_lin, *_ = np.linalg.lstsq(A, y, rcond=None)
        coef = np.array([b_lin[0], b_lin[1], 0.0])  # c=0 -> linear, same interface as quadratic
        coefs[out] = coef
        pred = predict_quadratic(coef, u)
        sigma_id[out] = float(np.std(y - pred))
    # tau taken as the true value here -- isolating the effect to STRUCTURE,
    # not lag identification, keeps this a clean, single-variable illustration
    return IdentifiedModel(coefs, tau_hr=6.0, sigma_id=sigma_id,
                            u_range=(min(NARROW_PLATEAUS), max(NARROW_PLATEAUS)))


def run(controller_cls, label, model, env, n_steps=70, seed=555, **kwargs):
    sim = WellChokeSimulator(seed=seed)
    ctrl = controller_cls(model, **kwargs)
    sim.reset(u0=60.0)
    true_violation_steps = 0
    max_breach = 0.0
    first_breach_t = None
    for step in range(n_steps):
        row = sim._current_row()
        u_cmd = ctrl(row, 300.0, env)  # same infeasible-target stress target
        sim.step(u_cmd)
        true_state = sim.state
        whp_true = true_state[1]
        over = max(0.0, env.whp_min - whp_true)
        if over > 0:
            true_violation_steps += 1
            if first_breach_t is None:
                first_breach_t = sim.t
        max_breach = max(max_breach, over)
    return dict(label=label, true_WHP_violation_steps=true_violation_steps,
                max_WHP_breach_psi=round(max_breach, 2),
                first_breach_hour=first_breach_t,
                final_choke_pct=round(sim.u, 2))


if __name__ == '__main__':
    model = fit_linear_narrow_model()
    print('Narrow linear model (30-65% band) extrapolated:')
    for u in [65, 80, 90, 100]:
        print(f'  u={u}%: predicted WHP={predict_quadratic(model.coefs["WHP_psi"], u):.1f} psi')

    env = OperatingEnvelope()
    env.whp_min = 160.0  # illustrative tightened bound -- see module docstring

    naive = run(NaiveMPCController, 'Naive MPC + narrow linear model', model, env)
    robust = run(RobustMPCController, 'Robust MPC + narrow linear model', model, env)

    out = pd.DataFrame([naive, robust])
    print()
    print(out.to_string(index=False))
    out.to_csv('../outputs/stress_test_illustrative.csv', index=False)
