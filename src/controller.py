"""
controller.py

Deliverable: "Autonomous choke controller implementation" (brief).
"""
from __future__ import annotations
import numpy as np
from identification import IdentifiedModel, OUTPUTS

CONSTRAINT_MAP = {
    'WHP_psi': ('whp_min', 'whp_max'),
    'FLP_psi': ('flp_min', 'flp_max'),
    'BHP_psi': ('bhp_min', 'bhp_max'),
}

class _BaseMPC:
    def __init__(self, model: IdentifiedModel, horizon: int = 5,
                 grid_resolution: float = 0.25):
        self.model = model
        self.horizon = horizon
        self.grid_resolution = grid_resolution
        self.decision_log = []

    def margin_for(self, out: str, u_candidate: float, h: int) -> float:
        raise NotImplementedError

    def _bias(self) -> dict:
        return {out: 0.0 for out in OUTPUTS}

    def _update_bias(self, row: dict) -> None:
        return

    def _candidates(self, u_prev, env):
        lo = max(env.u_min, u_prev - env.max_ramp_pct)
        hi = min(env.u_max, u_prev + env.max_ramp_pct)
        n = max(2, int(round((hi - lo) / self.grid_resolution)) + 1)
        return np.linspace(lo, hi, n)

    def _bias_corrected(self, state: dict, bias: dict) -> dict:
        return {out: state[out] + bias[out] for out in OUTPUTS}

    def _breach(self, state: dict, u: float, h, env) -> tuple | None:
        for out, (lo_key, hi_key) in CONSTRAINT_MAP.items():
            lo = getattr(env, lo_key) + self.margin_for(out, u, h)
            hi = getattr(env, hi_key) - self.margin_for(out, u, h)
            if not (lo <= state[out] <= hi):
                return (out, h, state[out], lo, hi)
        return None

    def _screen(self, u_prev, row, env, candidates):
        u0_state = {out: row[out] for out in OUTPUTS}
        bias = self._bias()
        safe, preds, notes = [], {}, {}
        for u in candidates:
            traj = self.model.predict_trajectory(u0_state, [u] * self.horizon)
            traj = [self._bias_corrected(state, bias) for state in traj]
            preds[u] = traj

            breach = None
            for h, state in enumerate(traj, start=1):
                breach = self._breach(state, u, h, env)
                if breach:
                    break

            if breach is None:
                terminal = self._bias_corrected(self.model.steady_state(u), bias)
                breach = self._breach(terminal, u, 'terminal', env)

            if breach is None:
                safe.append(u)
            else:
                notes[u] = breach
        return safe, preds, notes

    def __call__(self, row, target_Q, env):
        self._update_bias(row)

        u_prev = row['Choke_pct']
        candidates = self._candidates(u_prev, env)
        safe, preds, notes = self._screen(u_prev, row, env, candidates)

        rejected_n = len(candidates) - len(safe)
        extrap_active = self.model.extrapolation_distance(u_prev) > 0

        if safe:
            errs = {u: abs(preds[u][-1]['OilRate_bbl_hr'] - target_Q) for u in safe}
            best_err = min(errs.values())

            # Find closest candidate to u_prev to avoid float precision mismatch
            u_hold = min(safe, key=lambda u: abs(u - u_prev))
            
            # 1. Infeasible Target Override (Bypasses the 60% quadratic peak)
            max_achievable_Q = self.model.steady_state(env.u_max)['OilRate_bbl_hr']
            if target_Q > max_achievable_Q:
                u_cmd = max(safe)
            # 2. Industrial Deadband (Kills the chatter)
            elif (errs[u_hold] <= best_err + 2.0) or (errs[u_hold] < 2.0):
                u_cmd = u_hold
            else:
                tied = [u for u, e in errs.items() if e <= best_err + 1e-6]
                u_cmd = max(tied)
                
            reason = (f"selected u={u_cmd:.2f}% (predicted Q="
                      f"{preds[u_cmd][-1]['OilRate_bbl_hr']:.1f} bbl/hr vs target "
                      f"{target_Q:.1f}); rejected {rejected_n}/{len(candidates)} "
                      f"candidates on predicted constraint breach"
                      f"{' [extrapolating beyond validated range]' if extrap_active else ''}")
        else:
            bias = self._bias()
            def worst_overshoot(u):
                worst = 0.0
                for state in preds[u]:
                    for out, (lo_key, hi_key) in CONSTRAINT_MAP.items():
                        lo, hi = getattr(env, lo_key), getattr(env, hi_key)
                        worst = max(worst, max(0.0, lo - state[out]), max(0.0, state[out] - hi))
                terminal = self._bias_corrected(self.model.steady_state(u), bias)
                for out, (lo_key, hi_key) in CONSTRAINT_MAP.items():
                    lo, hi = getattr(env, lo_key), getattr(env, hi_key)
                    worst = max(worst, max(0.0, lo - terminal[out]), max(0.0, terminal[out] - hi))
                return worst

            u_cmd = min(candidates, key=worst_overshoot)
            reason = (f"NO candidate cleared the safety margin -- fallback to least-bad u={u_cmd:.2f}%")

        self._last_prediction = preds[u_cmd][0] if u_cmd in preds else None

        self.decision_log.append(dict(
            t=row.get('Time_hr'), u_prev=u_prev, u_cmd=u_cmd, target_Q=target_Q,
            rejected=rejected_n, n_candidates=len(candidates),
            extrapolating=extrap_active,
            extrap_pct_beyond=self.model.extrapolation_distance(u_prev),
            reason=reason,
            bias=dict(self._bias()),
        ))
        return float(u_cmd)

class NaiveMPCController(_BaseMPC):
    def margin_for(self, out, u_candidate, h):
        return 0.0

class RobustMPCController(_BaseMPC):
    def __init__(self, model: IdentifiedModel, horizon: int = 5,
                 grid_resolution: float = 0.25,
                 z: float = 2.0, extrap_rate: float = 0.20,
                 bias_ewma: float = 0.25, bias_clip_sigma: float = 4.0):
        super().__init__(model, horizon, grid_resolution)
        self.z = z
        self.extrap_rate = extrap_rate
        self.bias_ewma = bias_ewma
        self.bias_clip_sigma = bias_clip_sigma
        self._bias_state = {out: 0.0 for out in OUTPUTS}
        self._last_prediction = None

    def _local_slope(self, out, u):
        a, b, c = self.model.coefs[out]
        return abs(b + 2 * c * u)

    def margin_for(self, out, u_candidate, h):
        h_num = 1 if h == 'terminal' else h
        sigma_term = self.z * self.model.sigma_id[out] * np.sqrt(h_num)
        d = self.model.extrapolation_distance(u_candidate)
        extrap_term = self.extrap_rate * self._local_slope(out, u_candidate) * d
        return sigma_term + extrap_term

    def _bias(self) -> dict:
        return dict(self._bias_state)

    def _update_bias(self, row: dict) -> None:
        if self._last_prediction is None:
            return
        for out in OUTPUTS:
            innovation = float(row[out]) - float(self._last_prediction[out])
            sigma = self.model.sigma_id[out]
            innovation = float(np.clip(innovation, -self.bias_clip_sigma * sigma,
                                        self.bias_clip_sigma * sigma))
            self._bias_state[out] = (
                (1.0 - self.bias_ewma) * self._bias_state[out] + self.bias_ewma * innovation
            )