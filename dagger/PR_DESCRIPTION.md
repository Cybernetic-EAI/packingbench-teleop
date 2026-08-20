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

## E2 — corrections vs frame-matched clean demos (CLOSED: corrections win)

Both arms: smolvla_base + 4000 steps; base demos ∪ 2,265 correction frames
(6 scripted-expert takeovers) vs base demos ∪ 2,272 clean-demo frames.

**Corrections 5/5 vs clean 3/5 on the strict held-out band** (7/7 vs 5/7 on
the grid's lower half — split-robust), 11/12 vs 8/12 over the full grid, at
matched added frames. This is the empirical content of the "corrections beat
more demos" claim, and it survived a disclosed bias AGAINST it (a-e2-2: the
clean arm's demos came from the *fixed*, more competent scripted expert).
Grid note: the prereg described the grid as 6/6 held-out/in-band; it actually
has 5 poses inside the strict collection band — both splits reported.

## E3 — round-2 convergence + no-regression (CLOSED: 12/12)

**Success curve on the fixed 12-pose grid: 6/12 → 9/12 → 12/12**
(r0 → r1 → r2), including the +0.03 pose nothing else ever solved.
No-regression: in-band 4/7 (r1) → 7/7 (r2) — PASS. Intervention pressure:
round-1 human 8/12 episodes; round-2 scripted 9 interventions (6 policy_error)
over 42 episodes.

## E4 — multi-signal shadow gate (CLOSED: crosses the bar E1 failed)

Follow-up to E1's recall problem, fully offline (no new rollouts): adds two
kinematic signals computed from already-recorded traces — **stall** (windowed
joint motion below the q01 of successful calibration episodes, patience 3)
and **track** (commanded-vs-actual joint error above q99, patience 3) — OR'd
with the live disagreement rule. Prereg
`dagger/PREREG_multisignal_gate_e4.md` committed before any eval trace was
touched; evaluated once over all five shadow eval runs (60 episodes,
14 failures).

**The multi-signal gate is *informative* by the same preregistered rule E1
failed**: precision 0.615 > random-trigger p95 0.385 (99.9th percentile),
recall 0.571 ≥ 0.5. Disagreement-only on the same 60 episodes stays
uninformative (recall 0.429). Adding stall raised precision AND recall
(8/14 vs 6/14 failures caught, zero extra false summons — all 3 stall-first
summons were real failures) and more than doubled median warning time
(8.3 s → 18.3 s). Honest remainders: the preregistered secondary rule
("recall gain ≥ 0.15") missed by one catch (gain 0.143 = 2 failures; the bar
needed 2.1 — not claimed), and the track signal never fired (dead at q99;
reported as such).

## Also in this branch

- `dagger/shadow_gate_analysis.py`, `dagger/e2_e3_verdict.py`,
  `dagger/run_e2_e3_closeout.sh` — the analysis/orchestration used above.
- Scripted-expert execution fix (a-e2-2): tracking-gated virtual EE +
  stuck lift-and-replan; from-scratch held-out success 1/190 → 9/10.

🤖 Generated with [Claude Code](https://claude.com/claude-code)
