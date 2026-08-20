# feat/dagger-loop-experiments — measured interactive-IL loop: E1–E3

Base: `neil/run-compat`. Suggested reviewer: @ishaan-ghosh.

Rescues the previously-untracked SmolVLA/MuJoCo DAgger-loop code onto a real
branch and runs three preregistered experiments on it
(`dagger/PREREG_shadow_ablation_r2.md`, committed before any run; two
amendments, both pre-run and disclosed).

## E1 — shadow-mode gate validity (CLOSED)

Replayed the live summon rule over 24 gate-untouched eval episodes:
**precision 1.0** (3/3 summons were real failures; 96th percentile against a
matched-rate random-trigger baseline; zero false summons on successes) but
**recall 0.33** (6 of 9 failures silent), median warning 3.3 s. By the
preregistered rule the gate is **not yet "informative"** — it almost never
cries wolf but misses most held-out-band failures. Recall is the axis to buy
(multi-signal gate: OOD + stall + progress are the roadmap here).

## E2 — corrections vs frame-matched clean demos (numbers pending closeout)

Both arms: smolvla_base + 4000 steps; base demos ∪ 2,265 correction frames
(6 scripted-expert takeovers) vs base demos ∪ 2,272 clean-demo frames.
Primary readout: success on the 6 held-out-band grid poses.
Disclosed caveat (a-e2-2): the clean arm used the *fixed* scripted expert —
bias runs against the corrections hypothesis.

## E3 — round-2 convergence + no-regression (numbers pending closeout)

r0 0.50 → r1 0.75 → r2 (new) on the fixed 12-pose grid; no-regression rule:
r2 in-band ≥ r1 in-band − 1.

## Also in this branch

- `dagger/shadow_gate_analysis.py`, `dagger/e2_e3_verdict.py`,
  `dagger/run_e2_e3_closeout.sh` — the analysis/orchestration used above.
- Scripted-expert execution fix (a-e2-2): tracking-gated virtual EE +
  stuck lift-and-replan; from-scratch held-out success 1/190 → 9/10.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
