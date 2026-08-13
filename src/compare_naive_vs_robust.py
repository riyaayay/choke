"""
compare_naive_vs_robust.py

This is the evidence for the core differentiator, not just an assertion of it.

Both controllers are built from the SAME identified model (identification.py)
and the SAME brute-force search machinery (controller.py) -- the only
difference is whether the constraint screen uses margin=0 (Naive) or the
uncertainty-aware back-off (Robust). Both are then run against the TRUE
simulator (well_choke_simulator.py), which neither controller has access to
internally -- exactly the model-plant mismatch situation described in
Park et al. (2020, ISA Transactions 105) for choke-actuated MPC, and the
motivation for constraint back-off in Gracia et al. (2026) / Shen et al.
(2019).

Stress scenario: target = 300 bbl/hr, which is unreachable (true max at 100%
choke is ~176 bbl/hr) -- so both controllers are driven to push the choke as
open as their screening logic allows, i.e. straight at the edge of, and
beyond, the step test's validated 10-90% range. This is deliberately the
same "infeasible target -> operate at max achievable rate" situation as
Scenario C, used here as a stress test rather than a demo.
"""
import numpy as np
import pandas as pd

from well_choke_simulator import WellChokeSimulator, OperatingEnvelope
from identification import run_step_test, fit_model
from controller import NaiveMPCController, RobustMPCController


def evaluate(controller_cls, label, model, env, n_steps=80, seed=555, **kwargs):
    sim = WellChokeSimulator(seed=seed)
    ctrl = controller_cls(model, **kwargs)
    df = sim.run_closed_loop(ctrl, n_steps=n_steps, u0=60.0,
                              target_fn=lambda t: 300.0, seed=seed)

    # Ground truth check: compare the simulator's TRUE (noise-free) internal
    # state at every step against the envelope -- this is what the naive
    # controller cannot see and the robust controller is hedging against.
    # We re-run step-by-step to capture true state at each point.
    sim2 = WellChokeSimulator(seed=seed)
    ctrl2 = controller_cls(model, **kwargs)
    sim2.reset(u0=60.0)
    true_violations = 0
    worst_breach = {}
    for _ in range(n_steps):
        row = sim2._current_row()
        u_cmd = ctrl2(row, 300.0, env)
        sim2.step(u_cmd)
        true_state = sim2.state  # noise-free
        v = env.violations(true_state[1], true_state[2], true_state[3])
        if v:
            true_violations += 1
        for out_idx, out_name, lo_key, hi_key in [
            (1, 'WHP_psi', 'whp_min', 'whp_max'),
            (2, 'FLP_psi', 'flp_min', 'flp_max'),
            (3, 'BHP_psi', 'bhp_min', 'bhp_max'),
        ]:
            lo, hi = getattr(env, lo_key), getattr(env, hi_key)
            val = true_state[out_idx]
            over = max(0.0, lo - val, val - hi)
            worst_breach[out_name] = max(worst_breach.get(out_name, 0.0), over)

    avg_Q = df['OilRate_bbl_hr'].iloc[10:].mean()  # skip initial transient
    final_u = df['Choke_pct'].iloc[-1]
    n_rejected = sum(d['rejected'] for d in ctrl.decision_log)
    n_extrap_steps = sum(1 for d in ctrl.decision_log if d['extrapolating'])

    return dict(
        label=label, true_violation_steps=true_violations,
        worst_breach_WHP=worst_breach.get('WHP_psi', 0.0),
        worst_breach_FLP=worst_breach.get('FLP_psi', 0.0),
        worst_breach_BHP=worst_breach.get('BHP_psi', 0.0),
        avg_oil_rate=avg_Q, final_choke_pct=final_u,
        total_candidates_rejected=n_rejected, steps_extrapolating=n_extrap_steps,
    ), df, ctrl.decision_log


if __name__ == '__main__':
    df_step = run_step_test(seed=101)
    model, ss_table, diag = fit_model(df_step)
    env = OperatingEnvelope()

    naive_result, naive_df, naive_log = evaluate(NaiveMPCController, 'Naive (margin=0)', model, env)
    robust_result, robust_df, robust_log = evaluate(RobustMPCController, 'Robust (uncertainty-aware back-off)', model, env)

    results = pd.DataFrame([naive_result, robust_result])
    pd.set_option('display.width', 140)
    print(results.to_string(index=False))
    results.to_csv('../outputs/naive_vs_robust_comparison.csv', index=False)

    print('\nSample robust-controller decision log (last 5 steps):')
    for d in robust_log[-5:]:
        print(f"  t={d['t']:.0f}h  u={d['u_cmd']:.2f}%  {d['reason']}")
