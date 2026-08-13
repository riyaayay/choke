# Autonomous Production Choke Controller — Technical Submission

## How to run

```
cd src
python3 step_test_design.py           # open-loop step test -> outputs/plot_step_test.png
python3 identification.py             # model ID -> outputs/plot_model_fit.png, identified_model.json
python3 run_scenarios.py              # Scenarios A/B/C -> outputs/scenario_[A|B|C].png
python3 compare_naive_vs_robust.py    # core-differentiator evidence (submission envelope)
python3 stress_test_illustrative.py   # core-differentiator evidence (illustrative stress test)
python3 margin_dashboard.py           # operator-facing explainability dashboard
```

`well_choke_simulator.py` is the reconstructed stand-in simulator (see its own
docstring). Swap in the organizers' real simulator by dropping it in with the
same interface (`step`, `step_test`, `run_closed_loop`) — nothing else in this
codebase depends on the reconstruction's internals.

---

## 1. Hard constraints vs. open design space

| Non-negotiable (implemented literally) | Open design space (our choices, justified below) |
|---|---|
| Ts = 1 hr | Model structure & order |
| Choke 0–100%, ±5%/step ramp | Prediction horizon, candidate grid resolution |
| WHP/FLP/BHP are the only active constraints | Constraint-screening mechanism |
| Reject any candidate predicted to violate WHP/FLP/BHP | Cost function / candidate selection rule |
| Hit target if feasible, else max safe rate | Scenario A/B numeric targets (B's 100→150 given as brief's own example) |
| 3 named scenarios, exact 6-plot set per scenario | Explainability / margin-dashboard addition |

**Flagged ambiguities (not silently resolved):**
- No numeric WHP/FLP/BHP limits are given anywhere in the brief. We use the
  placeholder envelope shipped in `well_choke_simulator.py`
  (WHP 150–400, FLP 100–300, BHP 2500–3600 psi), explicitly flagged there as
  headroom-calibrated placeholders, not official limits.
- The presentation "template" link in the brief did not resolve to any
  content we could fetch (checked — no embedded hyperlink survived the PDF
  export). We instead used the `IDEA_Presentation_Format.pptx` template
  supplied directly, and mapped the brief's required presentation content
  (Process Understanding & Model / Control Strategy / Results) onto its
  slides.

---

## 2. Process Understanding & Model

**Step-test design** (`step_test_design.py`): 9 plateaus from 10% to 90%
choke, 18 hours each (~3× the observed lag), deliberately spanning a much
wider range than the reference dataset's 5 plateaus (30–65%). Rationale: our
research step found that identification quality degrades specifically in the
region a production-maximizing controller is driven toward, so validating as
much of that region as can safely be step-tested reduces (not eliminates)
that risk before closed-loop operation. See `plot_step_test.png`.

*Operational caveat, stated plainly*: on a real well, staging a step test
this close to the safe-operating boundary would normally be done
incrementally with margin checked at each step, not pre-scheduled exactly
like this. That caution is itself part of why the high-opening region tends
to stay under-sampled in practice — the exact condition our controller's
back-off logic is designed for.

**Model developed** (`identification.py`): quadratic steady-state gain per
output, `Y_ss(u) = a + b·u + c·u²`, fit by least squares on the plateau
tails, plus a single first-order lag `τ` (identified ≈ 4.1 h from the
transient shape; the reference dataset's visible settling suggests something
in the 5–8 h range, so this is presented as an estimate with acknowledged
uncertainty, not an exact recovery). See `plot_model_fit.png`.

We fit quadratic rather than linear because linear visibly under-fits the
curvature already present *inside* the tested range — a stronger and more
honest reason than "it happens to match the internal simulator" (which we
cannot know and do not assume about the real/official simulator).

Two uncertainty quantities are carried forward from identification, unused
by a conventional point-prediction MPC but central to our controller:
- `sigma_id[output]`: residual std of the fit, even within the tested range.
- `extrapolation_distance(u)`: 0 inside [10,90]%, growing linearly outside it.

---

## 3. Control Strategy

**Prediction methodology**: brute-force candidate evaluation (per brief FAQ
#5) — at each step, every reachable choke command within the ±5% ramp limit
is generated on a 0.25%-resolution grid (~41 candidates), and each is rolled
forward through the identified model for a 5-step horizon (not just 1 step),
because the ~4–6 h lag means a move that looks fine one step ahead can still
be heading toward a violation a few steps later.

**Choke-move selection logic**: among candidates that clear the constraint
screen, pick the one whose predicted next-step oil rate is closest to
target; ties (which only arise near true production-rate saturation) are
broken toward the *larger* choke opening, per the brief's own instruction to
operate at the maximum achievable rate when the target is infeasible.

**Constraint-handling approach — the core differentiator**: instead of
screening candidates against the model's raw point prediction (margin = 0,
the textbook brute-force-MPC baseline, `NaiveMPCController`), we screen
against a *tightened* bound:

```
margin(output, u, horizon_step h) = z · sigma_id[output] · sqrt(h)
                                   + extrap_rate · |local slope at boundary| · extrapolation_distance(u)
```

This is a lightweight, brute-force-compatible adaptation of the
**constraint back-off / tightening** idea from the robust-MPC literature —
not a novel invention, and not "unsolved" in general. What's underexplored
is applying it in exactly *this* setting: a single-well, brute-force-search,
hackathon-scale choke controller, where a full stochastic/robust MPC
formulation would be out of scope, but a margin sized from the
identification's own residuals and validated-range distance costs almost
nothing to add and is directly explainable to an operator.

Every decision is logged with a plain-language reason
(`RobustMPCController.decision_log`), feeding the constraint-margin
dashboard (`margin_dashboard.py`, `plot_margin_dashboard.png`) — the one
Step-4 addition we judged worth including, because it's a direct read-out of
the core differentiator rather than a separate feature.

---

## 4. Evidence for the core differentiator

We did **not** find, and are not claiming, a technique nobody has ever
applied to MPC. We're claiming: (a) naive point-prediction constraint
screening in brute-force choke MPC has a known, literature-documented
failure mode under model-plant mismatch, and (b) an established fix for that
failure mode is worth adapting into this specific, narrow, brute-force
hackathon setting where it isn't normally seen. Three pieces of evidence,
run against progressively more realistic conditions:

**A. Generic extrapolation-error table** (see PRESENTATION / research notes):
a linear model fit on the reference dataset's 30–65% band, evaluated at
higher openings, diverges from the true simulator by −6.6 psi (WHP) to
−66.7 psi (BHP) at 100% open — a systematic bias, not noise (noise σ on WHP
is 0.45 psi), growing with distance from the identification data.

**B. Illustrative stress test** (`stress_test_illustrative.py`) —
deliberately isolates the failure mode using (i) a plain linear fit on only
the reference dataset's band (a defensible, ordinary choice under time
pressure, not a strawman) and (ii) a WHP limit tightened to 158 psi
(illustrative only — not a claim about the real/official limit, just placed
close enough to the true full-open WHP of ~156.5 psi to give the failure
mode somewhere to occur):

| Controller | True WHP violation steps (of 70) | Max breach | First breach | Final choke |
|---|---|---|---|---|
| Naive MPC + narrow linear model | **42** | 1.16 psi | hour 28 | 100.0% |
| Robust MPC + narrow linear model | **0** | — | — | 94.5% |

The naive controller — trusting a model it never validated past 65% — walks
straight past a real limit for 42 of 70 hours. The robust controller, using
nothing but that same flawed model's own residuals and extrapolation
distance, holds back at 94.5% and never breaches, giving up under 3% of
final choke opening to do it.

**C. On the actual submission conditions** (`compare_naive_vs_robust.py`) —
our own wide (10–90%) step test + correctly-structured quadratic model +
the placeholder envelope's real headroom: naive and robust perform
**identically** (0 violations either way, same average production, both
settle at 100% open on an infeasible-target stress run). This is the honest
other half of the story: **the back-off costs nothing when it isn't needed**
and only bites when identification and true operating margin conspire
against a naive controller — which is exactly the situation nobody can rule
out in advance, since the real/official limits and simulator are unknown to
us.

---

## 5. Results — Scenarios A/B/C

All three scenarios (`run_scenarios.py`) run through `RobustMPCController`
built from the identified model, replacing `demo_scenarios.py`'s placeholder
proportional controller. Plots: `scenario_A.png`, `scenario_B.png`,
`scenario_C.png` (each with all six required trends: Target Oil Rate, Actual
Oil Rate, WHP, FLP, BHP, Choke Position).

| Scenario | Target | Final choke | Final Q | Envelope breaches |
|---|---|---|---|---|
| A — Startup to Target | 120 bbl/hr | 42.2% | 120.8 bbl/hr | 0 / 61 steps |
| B — Target Tracking | 100 → 150 bbl/hr | 61.8% | 146.8 bbl/hr | 0 / 81 steps |
| C — Infeasible Target | 400 bbl/hr | 100.0% | 175.5 bbl/hr | 0 / 61 steps |

**Safety performance**: zero constraint breaches across all three scenarios
on the measured trajectory, in every run.

**Lessons learned**: (1) identification quality matters most exactly where
it's hardest to validate — near the operating envelope the controller's own
objective pushes it toward; (2) a margin costs nothing when the model is
right and the envelope is generous, so there's little reason not to carry
one; (3) explainability (the decision log / dashboard) turned out to be
close to free once the back-off logic exists — every rejection already has
a concrete predicted-breach reason attached.

---

## 6. Checklist cross-reference (Step 5)

| Deliverable | Where |
|---|---|
| Python code | `src/*.py` |
| Open-loop step-test analysis | `step_test_design.py`, `plot_step_test.png` |
| Dynamic model identification | `identification.py`, `plot_model_fit.png`, `identified_model.json` |
| Autonomous choke controller | `controller.py` (`RobustMPCController`) |
| Results for all 3 scenarios | `run_scenarios.py`, `scenario_[A|B|C].png` |
| 6 required plots × 3 scenarios | included in each `scenario_*.png` (stacked) |
| Process Understanding & Model (presentation) | §2 above |
| Control Strategy (presentation) | §3 above |
| Results (presentation) | §5 above |

---

## References

- Park, J., Price, C., Pixton, D., Aghito, M., Nybø, R., Bjørkevoll, K., &
  Hedengren, J.D. (2020). Model predictive control and estimation of managed
  pressure drilling using a real-time high fidelity flow model.
  *ISA Transactions*, 105, 256–268. https://doi.org/10.1016/j.isatra.2020.05.035
- Gracia, V., Krupa, P., Fele, F., & Alamo, T. (2026). Artificial-reference
  tracking MPC with probabilistically validated performance on industrial
  embedded systems. *Control Engineering Practice*, 174.
  Preprint: https://arxiv.org/abs/2511.03603
- Shen, W., Li, Z., Huang, B., & Jan, N.M. (2019). Chance-constrained model
  predictive control for SAGD process using robust optimization
  approximation. *Industrial & Engineering Chemistry Research*, 58(26),
  11407–11418. https://doi.org/10.1021/acs.iecr.8b03207
