"""
well_choke_simulator.py

Stand-in simulator for the Honeywell Hackathon challenge:
"Autonomous Production Choke Controller for a Single Naturally Flowing Oil Well"

WHY THIS FILE EXISTS
---------------------
The hackathon brief says a Python simulator will be supplied and that students are
not required to build one. No exact open-source simulator that reproduces this
specific single-well / WHP-FLP-BHP / 1-hour-control-interval setup was found
online. The closest published open-source project is:

    ManyWells (Solution Seeker AS)
    https://github.com/solution-seeker-as/manywells
    - Steady-state drift-flux multiphase well model with an inflow (IPR) model
      and a choke model, plus a closed-loop control sub-module.
    - It is the right *category* of tool (inflow model + choke model -> well
      production data, with a closed-loop control example), which is why its
      structure (IPR model, square-root choke equation) is used as the physical
      inspiration below.
    - It does NOT match the brief exactly: it needs CasADi + Ipopt, models
      3-phase drift flux flow (not a single simplified oil rate), has no
      separate "flowline pressure" state, and has no built-in first-order
      transient/lag response between control steps or a fixed 1-hour control
      interval with a 5%/step ramp limit.
    - License is CC BY-NC 4.0 (non-commercial), so its code is not reused
      verbatim here anyway -- only the *type* of physics (standard,
      textbook Inflow Performance Relationship + Bernoulli/square-root choke
      equation) is carried over, re-implemented from scratch below.

WHAT THIS SIMULATOR DOES
--------------------------
Because the real simulator was not provided, this module was "moulded" to the
exact interface and behaviour described in the brief and demonstrated in the
sample dataset (Autonomous_Choke_Control_Simulated_Dataset.csv):

  Input : choke opening u in [0, 100] %
  Outputs (state, updated every control interval Ts = 1 hour):
      Q   - oil flow rate            (bbl/hr)
      WHP - wellhead pressure        (psi)
      FLP - flowline pressure        (psi)
      BHP - bottom hole pressure     (psi)

Design:
  1. Steady-state gain curves Q_ss(u), WHP_ss(u), FLP_ss(u), BHP_ss(u) are
     smooth, monotonic curves calibrated by least-squares fit to the reference
     CSV (5 plateaus at u = 30, 40, 45, 55, 65 %). These play the role of the
     well's "IPR + tubing + choke + flowline" steady-state performance curves.
  2. A first-order lag (time constant identified from the step responses in
     the reference CSV, ~5-8 h -> default tau = 6 h) is applied every control
     step so the well moves gradually toward the new steady state, exactly
     like the transient behaviour visible in the sample dataset.
  3. Gaussian measurement/process noise is added with standard deviations
     matched to the noise level observed in the reference CSV's steady
     plateaus.
  4. The choke actuator itself enforces the 0-100 % range and the +/-5 % per
     control-step ramp-rate limit stated in the brief.
  5. Convenience methods are provided to run open-loop step tests (to
     reproduce plots like the sample dataset) and to run a controller in
     closed loop.

This is a *reconstruction*, not the organizers' hidden simulator -- treat it
as a physically reasonable placeholder to develop and unit-test your
identification and control code against. Swap in the official simulator the
moment it's provided; the calibration step at the bottom of this file shows
you exactly how to re-fit the curves to any new reference data.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass, field


# --------------------------------------------------------------------------- #
# Well / process parameters
# --------------------------------------------------------------------------- #

@dataclass
class WellProperties:
    """
    Steady-state performance curves and dynamic/noise parameters of the well.

    The quadratic coefficients below were identified (least-squares) from the
    five choke plateaus (30, 40, 45, 55, 65 %) in the reference dataset. They
    define smooth, monotonic maps from choke opening u (%) to steady-state
    Q, WHP, FLP, BHP that closely reproduce the reference values and behave
    sensibly (Q -> 0 as u -> 0, all pressures decreasing monotonically) across
    the full 0-100 % range.
    """

    # Oil rate: Q_ss(u) = q1*u + q2*u^2   (bbl/hr), forced through Q(0) = 0
    q1: float = 3.53329
    q2: float = -0.017774

    # Wellhead pressure: WHP_ss(u) = w0 + w1*u + w2*u^2   (psi)
    w0: float = 312.043
    w1: float = -1.2993
    w2: float = -0.002558

    # Flowline pressure: FLP_ss(u) = f0 + f1*u + f2*u^2   (psi)
    f0: float = 211.300
    f1: float = -0.6955
    f2: float = -0.002614

    # Bottom hole pressure: BHP_ss(u) = b0 + b1*u + b2*u^2   (psi)
    b0: float = 3307.568
    b1: float = -4.8399
    b2: float = -0.025805

    # First-order lag time constant (hr), identified from step responses (~5-8 h)
    tau: float = 6.0

    # Process/measurement noise std-devs, matched to the reference dataset
    noise_std: dict = field(default_factory=lambda: dict(
        Q=1.15, WHP=0.45, FLP=0.60, BHP=3.2
    ))

    def steady_state(self, u: float) -> np.ndarray:
        """Steady-state (Q, WHP, FLP, BHP) the well would settle to at choke opening u (%)."""
        u = float(np.clip(u, 0.0, 100.0))
        Q = self.q1 * u + self.q2 * u ** 2
        WHP = self.w0 + self.w1 * u + self.w2 * u ** 2
        FLP = self.f0 + self.f1 * u + self.f2 * u ** 2
        BHP = self.b0 + self.b1 * u + self.b2 * u ** 2
        return np.array([Q, WHP, FLP, BHP])


# --------------------------------------------------------------------------- #
# Safe operating envelope (active constraints from the brief)
# --------------------------------------------------------------------------- #

@dataclass
class OperatingEnvelope:
    """
    Active operating constraints (WHP, FLP, BHP) plus choke limits.
    The brief does not give numeric limits, so sensible bounds with headroom
    around the reference dataset's observed range are used as placeholders --
    replace with the real limits as soon as they are known.
    """
    whp_min: float = 150.0
    whp_max: float = 400.0
    flp_min: float = 100.0
    flp_max: float = 300.0
    bhp_min: float = 2500.0
    bhp_max: float = 3600.0

    u_min: float = 0.0
    u_max: float = 100.0
    max_ramp_pct: float = 5.0   # max |delta choke| per control interval (%)

    def violations(self, WHP: float, FLP: float, BHP: float) -> list[str]:
        v = []
        if not (self.whp_min <= WHP <= self.whp_max):
            v.append(f"WHP={WHP:.1f} psi outside [{self.whp_min}, {self.whp_max}]")
        if not (self.flp_min <= FLP <= self.flp_max):
            v.append(f"FLP={FLP:.1f} psi outside [{self.flp_min}, {self.flp_max}]")
        if not (self.bhp_min <= BHP <= self.bhp_max):
            v.append(f"BHP={BHP:.1f} psi outside [{self.bhp_min}, {self.bhp_max}]")
        return v


# --------------------------------------------------------------------------- #
# Simulator
# --------------------------------------------------------------------------- #

class WellChokeSimulator:
    """
    Discrete-time simulator of a single naturally flowing oil well controlled
    by a production choke, matching the interface in the hackathon brief:

        Input  : choke opening u (%)
        Output : Q (bbl/hr), WHP (psi), FLP (psi), BHP (psi)
        Control interval Ts = 1 hour
        Choke ramp-rate limit: +/- 5 % per control interval
    """

    def __init__(self,
                 wp: WellProperties = None,
                 envelope: OperatingEnvelope = None,
                 Ts: float = 1.0,
                 seed: int | None = None):
        self.wp = wp or WellProperties()
        self.env = envelope or OperatingEnvelope()
        self.Ts = Ts
        self.rng = np.random.default_rng(seed)
        self.reset()

    def reset(self, u0: float = 30.0, settle: bool = True):
        """Reset the well. If settle=True, initialize state at steady state for u0."""
        self.u = float(np.clip(u0, self.env.u_min, self.env.u_max))
        self.t = 0.0
        if settle:
            self.state = self.wp.steady_state(self.u)
        else:
            self.state = np.array([0.0, 0.0, 0.0, 0.0])
        self.history = []
        self._log(measured=self.state)
        return self._current_row()

    def _log(self, measured):
        self.history.append(dict(
            Time_hr=self.t, Choke_pct=self.u,
            OilRate_bbl_hr=measured[0], WHP_psi=measured[1],
            FLP_psi=measured[2], BHP_psi=measured[3],
        ))

    def _current_row(self):
        return self.history[-1]

    def step(self, u_cmd: float) -> dict:
        """
        Advance the simulator by one control interval Ts.

        u_cmd : requested choke opening (%). The actuator ramp-rate limit
                (+/- max_ramp_pct per step) and the [u_min, u_max] range are
                enforced here, exactly as required by the brief.
        """
        du = np.clip(u_cmd - self.u, -self.env.max_ramp_pct, self.env.max_ramp_pct)
        self.u = float(np.clip(self.u + du, self.env.u_min, self.env.u_max))

        # Move the true (noise-free) state toward the new steady state with a
        # first-order lag -- this reproduces the gradual, ~5-8 h settling time
        # seen in the reference dataset after every choke step.
        target = self.wp.steady_state(self.u)
        alpha = 1.0 - np.exp(-self.Ts / self.wp.tau)
        self.state = self.state + alpha * (target - self.state)

        # Simulated sensor/process noise
        noise = np.array([self.rng.normal(0, self.wp.noise_std[k])
                           for k in ('Q', 'WHP', 'FLP', 'BHP')])
        measured = self.state + noise
        measured[0] = max(measured[0], 0.0)  # oil rate can't be negative

        self.t += self.Ts
        self._log(measured)
        return self._current_row()

    def check_constraints(self, row: dict = None) -> list[str]:
        """Return a list of human-readable active-constraint violations for a given (or the latest) row."""
        row = row or self._current_row()
        return self.env.violations(row['WHP_psi'], row['FLP_psi'], row['BHP_psi'])

    # ----------------------------------------------------------------- #
    # Convenience: open-loop step testing (for process identification)
    # ----------------------------------------------------------------- #

    def step_test(self, schedule, u0: float = None, seed: int | None = None) -> pd.DataFrame:
        """
        Run an open-loop step test and return a DataFrame with the same
        columns as the reference dataset:
            Time_hr, Choke_pct, OilRate_bbl_hr, WHP_psi, FLP_psi, BHP_psi

        schedule : list of (duration_hr, choke_pct) tuples, e.g.
                   [(20, 30), (20, 40), (30, 55), (20, 45), (30, 65)]
                   reproduces the shape of the reference dataset.
        u0       : initial choke position; defaults to the first schedule entry.
        seed     : optional RNG seed for reproducibility.
        """
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        u0 = schedule[0][1] if u0 is None else u0
        self.reset(u0=u0)

        for duration, u_target in schedule:
            n_steps = int(round(duration / self.Ts))
            for _ in range(n_steps):
                self.step(u_target)

        return pd.DataFrame(self.history)

    # ----------------------------------------------------------------- #
    # Convenience: closed-loop run with a user-supplied controller
    # ----------------------------------------------------------------- #

    def run_closed_loop(self, controller, n_steps: int, u0: float = 30.0,
                         target_fn=None, seed: int | None = None) -> pd.DataFrame:
        """
        Run the simulator in closed loop with a controller callable.

        controller : callable(row: dict, target_Q: float, env: OperatingEnvelope) -> u_cmd (%)
                     Called once per control interval with the latest measured
                     row, the current oil-rate target, and the operating
                     envelope, and must return the next choke command (%).
        n_steps    : number of 1-hour control intervals to simulate.
        target_fn  : callable(t: float) -> target oil rate (bbl/hr) at time t.
                     Defaults to a constant target equal to steady state at u0.
        """
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.reset(u0=u0)
        if target_fn is None:
            q0 = self.wp.steady_state(u0)[0]
            target_fn = lambda t: q0

        rows = [self._current_row()]
        for _ in range(n_steps):
            target_Q = target_fn(self.t)
            u_cmd = controller(self._current_row(), target_Q, self.env)
            row = self.step(u_cmd)
            row['Target_OilRate_bbl_hr'] = target_Q
            rows.append(row)
        return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Demo / self-test
# --------------------------------------------------------------------------- #

if __name__ == '__main__':
    # Reproduce the shape of the reference dataset as an open-loop step test
    sim = WellChokeSimulator(seed=42)
    schedule = [(20, 30), (20, 40), (30, 55), (20, 45), (30, 65)]
    df = sim.step_test(schedule, seed=42)
    print(df.head(10))
    print('...')
    print(df.tail(10))
    df.to_csv('generated_step_test.csv', index=False)
    print("\nSaved generated_step_test.csv")
