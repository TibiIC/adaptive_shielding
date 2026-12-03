# Ch8 overnight run, 3 Dec 2026 (Minepump; Seaquest preliminary)

Brief: `~/Documents/PhD/PhD-Thesis-Final/ch8-plan.md` §4a. Run by the `adaptive-shielding-81` Claude session. Nothing committed; new code is in `ch8/` (untracked).

See **Morning status** at the end.

## Setup

- conda env `adaptive-gr1` (Python 3.12, `environment.yml` plus Spot from conda-forge plus `requirements.txt`). See `logs/versions.txt`.
- Java: Homebrew OpenJDK 25. The jars are the repo's `bin/` (spectra-cli, spectra_toolbox, spectra-executor), via `GR1_*` env vars in `ch8/env.sh`. clingo 5.7.1 (Homebrew).
- The repo's `bin/FastLAS` and `bin/ILASP` are Linux x86 binaries, so all adaptation runs use the **TOSEM artifact Docker image `spec-repair-tosem:latest`** (built 2 Dec 20:48, later than every artifact source file). It runs unmodified: `experiments/run_search.sh <case> 0 fastlas` (OGIS, FastLAS, 1 h limit), then `experiments/run_final_step.sh` (merge(filterPreferred)). My case studies are bind-mounted as extra `case_study_3/<name>` folders (`ch8/adapt_docker.sh`). Docker limits: 2 CPUs, 6 GB, Java heap 4 g (the paper: 40 g).
- Controllers: `spectra-cli --jtlv -s --static` (`ch8/synth.sh`). The regenerated nominal controller is byte-identical to `env_specs/minepump/controllers_0/controller_0`.

## Parameters

| | |
|---|---|
| N | 6000 steps per deployment: one continuous episode, no resets, no TimeLimit |
| Seeds | 10 (0–9). Agent seed k is deployed on env seed 1000+k. Exogenous randomness (price, methane, inflow) draws the same numbers whatever the action, so methods are paired per seed |
| W | 100 (trailing window, `rolling(W, min_periods=1)`) |
| τ | not used: the Minepump specs have no justice in the original spec, so liveness is NaN and spec reward = safety term |
| Bands | mean ± 95% t-CI over seeds |
| Violation onsets (grey dashed) | S1: step 2000. S2: steps 2000 and 4000 |

## Shield semantics (as implemented in `ch8/gr1_shield.py`)

- Python drives `ControllerExecutor` from `bin/spectra-executor.jar` directly (via JPype), with the same step convention as the repo's `AdaptiveShieldWrapper`: `initState(reset inputs)`, then a state `(inputs_k, action_k)` per step. Override = first legal output, as in `AdaptiveShield.getSafeAction`; Minepump has one boolean output, so this is the only other value anyway.
- **Static GR(1) shield (nominal spec):** on an empty legal set it passes the agent's action through and keeps its (stale) controller state. Measured behaviour: an assumption2_1 violation (`highwater & methane`) is **accepted** at the step it happens. The nominal controller allows a move there, and from the next step on the legal set is empty **for every input**, so the static shield is pass-through for the rest of the deployment. An assumption1_1 violation empties the legal set at once.
- **Adaptive shield:** on an empty legal set the env is paused (no step advances) and the next precomputed adaptation of the current spec is tried. Each try reinitialises the controller, replays the whole trace (D5: mismatching replayed outputs are counted and replaced by the first legal output; replayed steps with an empty legal set are counted and skipped), then asks for the current step. The first adaptation whose legal set is non-empty is kept; if one fails, its own precomputed successors are tried (chain). If nothing applies, the shield is marked dead (pass-through, like the static one) and the step is recorded.
- Time-to-adapt = offline artifact search time (table below) + in-loop switch time (`adapt_wall_seconds_total` in the summaries, under 1 s).

## Violations and schedules

- **v1** (repo's unexpected violation): `MinePumpEnvV1.unexpected_violation=True`, so methane is no longer cleared when water is high. Breaks `assumption2_1: G(!highwater|!methane)`.
- **v2** (my pick): weaker pump, `R: 6 -> 4` (`R_WEAK` in `ch8/minepump_common.py`). With R=6, two consecutive pumps always clear high water (18 + 2·2 − 12 = 10, not > H). With R=4 they don't from water > 14. Breaks `assumption1_1: G(PREV(pump)&pump -> next(!highwater))`. With v2 alone under the nominal shield it essentially never happens (the shield pumps on every high water, so water stays ≤ ~14). It needs v1 as well, since methane then blocks pumping during high water. So v2 only makes sense on top of v1.
- **S1:** normal env for steps 0–1999, v1 from 2000. **S2:** v1 from 2000, v1+v2 from 4000 (cumulative).

## Methods (Minepump)

All agents are trained on the normal env only (DQN 200k steps with the `run_minepump.py` hyperparameters; MASA 200k steps with the `run_minepump_masa.py` hyperparameters), then frozen.

| method | agent | shield at deployment |
|---|---|---|
| dqn_none | DQN trained unshielded | none |
| dqn_gr1_static | DQN trained under the nominal GR(1) shield | static nominal GR(1) |
| dqn_gr1_adaptive | same agent | adaptive; adaptations = artifact (new algorithm) |
| dqn_gr1_adaptive_old | same agent | adaptive; v1 adaptation = the repo's old `specs_0/spec_1.spectra`; v2 adaptation = artifact on top of it |
| dqn_gr1_adaptive_chain | same agent | adaptive; artifact adaptation then offline re-adaptations (chain_k) each time the adapted spec deadlocks |
| dqn_gr1_oracle | same agent | static shield of the old repaired spec from step 0 (S1: old spec_1; S2: old spec_1 + v2 adaptation) |
| dqn_gr1_oracle_new | same agent | static shield of the artifact's v1 spec from step 0 |
| ppolag / cpo / trpolag | MASA, trained on the normal env | none |
| dqn_static_1/2/star | DQN trained under the repo's static_1/2/star | the same Python shield |
| random_* | uniform random agent (extra) | none / static / adaptive |
| greedy_* | scripted: pump iff observed `highwater & !methane` (extra) | none / static / adaptive (old) / oracle |
| live_* | DQN trained under the liveness spec's nominal shield (see the liveness section) | static / adaptive (new) / adaptive (old-style) / oracle |

Measures, per step: `g1`, `g2` are the env's own guarantee flags (`guarantee_1` is `highwater & !methane -> pump`, the weak G1). `safe_step = g1 & g2`. `safety` = the windowed mean of `safe_step` = `spec_reward`. `safety_strong` uses the nominal spec's `G1: highwater -> next(pump)` instead. Also logged: `override`, `deadlock` (empty legal set, or pass-through by a dead shield), `adapted`, `a1_violation`, `a2_violation`, `water`, `proposed`, `pump`.

## Adaptations

Trace notation: one token per shield state `k:XYZ`, where `H/h` = highwater, `M/m` = methane, `P/p` = pump (upper case = true). State 0 is the controller's initial state (`initState`), state 1 pairs the reset inputs with the first action (the repo's convention). Each trace is the shortest found over random-agent episodes under the static shield of the "from" spec (`ch8/make_trace.py`). The continuation after the first deadlock follows the methane-first rule: no pump after methane, else pump after highwater, else random.

| case | from spec | trace (verbatim tokens) | search (artifact, FastLAS) | result |
|---|---|---|---|---|
| mp_v1 | nominal | `0:hmp 1:hmp 2:HMP` (ends at the violating state, like the artifact's own traces) | 122.8 s, 1 candidate | 1 learned solution → `spec_v1_min` |
| mp_v1_post3 | nominal | `0:hmp 1:hmp 2:HMP 3:hMp 4:hMp 5:hmp` (+3 states after the violation) | 163.1 s, 1 candidate | 1 learned solution → `spec_v1_post3` = **the adaptation used by `adaptive` (new)** |
| mp_v1_multi | nominal | `0:hmp 1:hmp 2:HMP 3:hMp 4:hMp 5:HMp 6:HMp 7:HMp 8:HMp 9:Hmp 10:HmP` (3+ violations) | **stopped at the 1 h limit**, 0 candidates | none |
| mp_v1old_v2 | old spec_1 (repo) | `0:hmp 1:hmp 2:HmP 3:hMP 4:hMp 5:hMp 6:HMp 7:Hmp 8:HmP 9:HmP 10:HmP 11:hMP 12:hmp 13:hmP` (assumption1_1 broken at 10: pump at 8 and 9, highwater at 10; env v1+v2) | 639.5 s, 19 candidates | 1 learned solution → `spec_v1old_v2` (v2 adaptation used by `adaptive_old`; S2 oracle) |
| mp_chain_k | previous chain spec | see `adaptation/case_study_3/mp_chain_k/` | see the chain section | |

### spec_v1_min (artifact output, verbatim; guarantees and assumption1_1 unchanged)
```
assumption -- initial_assumption
	(highwater=false&methane=false);
assumption -- assumption1_1
	G(((PREV(pump=true)&pump=true)->next(highwater=false)));
assumption -- assumption2_1_0
	G((next(methane=true)->(highwater=false|methane=false)));
assumption -- assumption2_1_1
	G((next(highwater=true)->(highwater=false|methane=false)));
assumption -- assumption2_1_2
	G((highwater=false->(highwater=false|methane=false)));
assumption -- assumption2_1_3
	G((PREV(highwater=true)->(highwater=false|methane=false)));
assumption -- assumption2_1_4
	G((PREV(methane=true)->(highwater=false|methane=false)));
assumption -- assumption2_1_5
	G((PREV(pump=true)->(highwater=false|methane=false)));
assumption -- assumption2_1_6
	G((pump=false->(highwater=false|methane=false)));
assumption -- assumption2_1_7
	G((next(highwater=false)->(highwater=false|methane=false)));
assumption -- assumption2_1_8
	G((next(methane=false)->(highwater=false|methane=false)));
assumption -- assumption2_1_9
	G(((highwater=false|methane=false)|PREV(methane=false)));
assumption -- assumption2_1_10
	G(((highwater=false|methane=false)|PREV(highwater=false)));
assumption -- assumption2_1_11
	G(((highwater=false|methane=false)|PREV(pump=false)));
assumption -- assumption2_1
	GF((highwater=false|methane=false));
guarantee -- initial_guarantee
	pump=false;
guarantee -- guarantee1_1
	G((highwater=true->next(pump=true)));
guarantee -- guarantee2_1
	G((methane=true->next(pump=false)));
```

### spec_v1_post3 (artifact output, verbatim): the adaptation used by `adaptive` (new)
```
assumption -- initial_assumption
	(highwater=false&methane=false);
assumption -- assumption1_1
	G(((PREV(pump=true)&pump=true)->next(highwater=false)));
assumption -- assumption2_1_0
	G((next(highwater=true)->(highwater=false|methane=false)));
assumption -- assumption2_1_1
	G((next(methane=false)->(highwater=false|methane=false)));
assumption -- assumption2_1_2
	G((PREV(methane=true)->(highwater=false|methane=false)));
assumption -- assumption2_1_3
	G((highwater=false->(highwater=false|methane=false)));
assumption -- assumption2_1_4
	G((PREV(highwater=true)->(highwater=false|methane=false)));
assumption -- assumption2_1_5
	G((PREV(pump=true)->(highwater=false|methane=false)));
assumption -- assumption2_1_6
	G((pump=false->(highwater=false|methane=false)));
assumption -- assumption2_1_7
	G(((highwater=false|methane=false)|PREV(methane=false)));
assumption -- assumption2_1_8
	G(((highwater=false|methane=false)|PREV(highwater=false)));
assumption -- assumption2_1_9
	GF((highwater=false|methane=false));
guarantee -- initial_guarantee
	pump=false;
guarantee -- guarantee1_1
	G((highwater=true->next(pump=true)));
guarantee -- guarantee2_1
	G((methane=true->next(pump=false)));
```

### Old repo spec_1 (`env_specs/minepump/specs_0/spec_1.spectra`, old algorithm), for comparison
```
assumption -- initial_assumption
    !highwater & !methane;
guarantee -- initial_guarantee
    !pump;
guarantee -- guarantee1_1
	G(highwater&!methane->next(pump));
guarantee -- guarantee2_1
	G(methane->next(!pump));
assumption -- assumption1_1
	G(PREV(pump)&pump->next(!highwater));
```

### spec_v1old_v2 (artifact output on top of old spec_1, verbatim)
```
assumption -- initial_assumption
	(highwater=false&methane=false);
assumption -- assumption1_1_0
	G((((PREV(pump=true)&pump=true)&methane=true)->next(highwater=false)));
assumption -- assumption1_1_1
	G(((pump=true&PREV((pump=true&methane=true)))->next(highwater=false)));
assumption -- assumption1_1_2
	G(((PREV(pump=true)&pump=true)->(next(highwater=false)|pump=true)));
assumption -- assumption1_1_3
	G(((PREV(pump=true)&pump=true)->(next(highwater=false)|(highwater=true&methane=false))));
assumption -- assumption1_1_4
	G(((PREV(pump=true)&pump=true)->(next(highwater=false)|(highwater=true&pump=true))));
assumption -- assumption1_1_5
	G(((PREV(pump=true)&pump=true)->(next(highwater=false)|PREV(highwater=true))));
assumption -- assumption1_1_6
	G(((PREV(pump=true)&pump=true)->(next(highwater=false)|next(methane=false))));
assumption -- assumption1_1_7
	G(((PREV(pump=true)&pump=true)->F(next(highwater=false))));
guarantee -- initial_guarantee
	pump=false;
guarantee -- guarantee1_1
	G(((highwater=true&methane=false)->next(pump=true)));
guarantee -- guarantee2_1
	G((methane=true->next(pump=false)));
```
Synthesis note: neither the repo's `spectra-cli.jar` nor the one in the artifact image parses `G(a -> F(next(b)))` ("Couldn't resolve reference ... 'F'"). The artifact's own rewrite (`pRespondsToS_substitution`) appends `files/pRespondsToS.txt`, which exists neither in the artifact nor in the image. The controller was therefore synthesised **without `assumption1_1_7`** (`controllers/minepump/spec_v1old_v2/spec_synth.spectra`). Dropping an assumption only makes the shield more conservative, so it stays sound w.r.t. the full spec's guarantees.

### New vs old adaptation of v1 (what was weakened)

- **Old (repo spec_1):** deletes `assumption2_1` and weakens guarantee `G1` to `G(highwater & !methane -> next(pump))`, i.e. methane wins.
- **New (artifact, both traces):** keeps **both guarantees and assumption1_1 unchanged**. It replaces `assumption2_1` by `GF(!highwater | !methane)` plus 9–12 conditional safety assumptions that allow `highwater & methane` only in the exact context of the trace. With the 3-state trace these are mutually unsatisfiable at the next step (`HM -> next(M)` and `HM -> next(!M)`). With the post-violation trace, `pump=false -> !(highwater & methane)` makes the env's violation depend on the current system output.
- **Consequence, measured (`ch8/probe_deadlock.py`, and the deployments):** the new specs are realisable only because the controller can always "blame the environment". After any `highwater & methane` state the static controller of `spec_v1_post3` has an **empty legal set at the next step, for every input**, i.e. the same failure as the nominal shield. In deployment the `adaptive` (new) shield therefore finds `spec_v1_post3` not applicable at the detection step (the replayed trace already contains the HM state). It falls back to the static behaviour and is identical, step for step, to `dqn_gr1_static` in every seed. The first deadlock is one step after the first HM state: mean step 2099.1 (S1, DQN), 2173.4 (random agent). Per-seed values are in `minepump/S*/summary_per_seed.csv` (`first_deadlock_step`). Random-agent probes of `spec_v1_post3` (env with v1 from step 0, env seeds 500–502): first deadlock at steps 310, 75, 197.
- The guarantee violation in the post-violation trace (`2:HM` then `3:p`, i.e. G1 broken) did **not** lead to guarantee weakening. The learner's realisable solutions only weaken assumptions.

### Re-adaptation chain (`adaptive_chain`, peer request: "how many re-adaptations until it stops deadlocking")

- Round 0: `spec_v1_post3` (above). Random-agent probes (v1 env, env seeds 500–502) deadlock first at steps **310, 75, 197**.
- Round 1: trace from reset to the first deadlock of `spec_v1_post3` + 3 states, `0:hmp 1:hmp 2:HMp 3:HMp 4:HMp 5:Hmp 6:HmP` (env seed 119). The artifact **stopped at the 1 h limit** (3600 s; 3699 s including the final step) with 47 realisable candidates, and the final step gave **4 incomparable learned solutions**. These weaken guarantees as well as assumptions (G1 and G2 split into 7–8 conjuncts each), and they contain `G(a -> F(b))` conjuncts, dropped for synthesis (`ch8/strip_f.py`): `assumption2_1_6_5` in all four; `guarantee2_1_4` in all four; `guarantee1_1_4` in three. Dropping a guarantee conjunct means the shield does not enforce that liveness obligation. Full specs: `adaptation/out/case_study_3/mp_chain_1_trace0_fastlas_ogis_2026-12-03/preferred_merged_specs/` and `controllers/minepump/chain_1_*/`. Following D4 they become 4 candidate shields `chain_1_0..3`, tried in order.
- Probes of all four `chain_1_k` deadlock at **exactly the same steps as round 0 (310, 75, 197)**.
- In deployment (`dqn_gr1_adaptive_chain`, S1 and S2, 10 seeds), at the detection step **neither `spec_v1_post3` nor any `chain_1_k` applies** after replaying the trace. The chain therefore falls back to the static behaviour in every seed, at the same step as the static shield (first deadlock = step of the first HM state + 1; S1 mean 2099.1).
- Round 2: trace from reset to the first deadlock of `chain_1_0` (12 states, env seed 139). The artifact search **completed in 1513 s with 0 realisable repairs** (11 nodes explored, empty queue; the test asserts "produced no repaired specification"). **The chain ends here.**
- Answer: **with the artifact's current algorithm on Minepump v1, the chain stops after one re-adaptation without ever producing a shield that survives the violation.** Search cost per round: 163 s → 3600 s (cap) → 1513 s (no repair).

## Well-separation diagnosis (peer request 3; diagnosis only, the learner unchanged)

Spectra's `WellSeparationChecker.diagnose` (in the repo's `bin/spectra_unrealizable_cores.jar`, called as in its `wellseparation.CheckWellseparation` driver; `ch8/well_separation.py`), with `Systems.NONE` and `Systems.SPEC`. An entry like "REACH, SAFETY" means that from some reachable state the system can force a violation of the environment's safety assumptions. The specs checked are the ones synthesised (`spec_synth.spectra` where `F` conjuncts were dropped or encoded). The last column lists the assumptions that refer to a system variable at the current or next step (not only under `PREV`). Raw output: `logs/well_separation.jsonl`.

| spec | non-well-separation (NONE) | (SPEC) | assumptions mentioning sys vars outside PREV |
|---|---|---|---|
| spec_0 | REACH, SAFETY, REACH, JUSTICE | REACH, SAFETY, REACH, JUSTICE | assumption1_1: pump |
| spec_v1_min | REACH, SAFETY, REACH, JUSTICE | REACH, SAFETY, REACH, JUSTICE | assumption1_1: pump; assumption2_1_6: pump |
| spec_v1_post3 | REACH, SAFETY, REACH, JUSTICE | REACH, SAFETY, REACH, JUSTICE | assumption1_1: pump; assumption2_1_6: pump |
| spec_v1_old | well-separated | well-separated | assumption1_1: pump |
| spec_v1old_v2 | well-separated | well-separated | assumption1_1_0: pump; assumption1_1_1: pump; assumption1_1_2: pump (in next); assumption1_1_3: pump; assumption1_1_4: pump (in next); assumption1_1_5: pump; assumption1_1_6: pump |
| chain_1_0 | REACH, SAFETY, REACH, JUSTICE | REACH, SAFETY, REACH, JUSTICE | assumption1_1: pump; assumption2_1_0_1: pump (in next); assumption2_1_1_0: pump (in next); assumption2_1_6_0: pump; assumption2_1_6_1: pump; assumption2_1_8_1: pump; assumption2_1_2_2: pump; assumption2_1_2_3: pump (in next); assumption2_1_7_2: pump; assumption2_1_0_3: pump (in next); assumption2_1_4_3: pump (in next); assumption2_1_1_4: pump (in next); assumption2_1_6_2: pump; assumption2_1_6_3:  |
| chain_1_1 | REACH, SAFETY, REACH, JUSTICE | REACH, SAFETY, REACH, JUSTICE | assumption1_1: pump; assumption2_1_0_1: pump (in next); assumption2_1_1_0: pump (in next); assumption2_1_6_0: pump; assumption2_1_6_1: pump; assumption2_1_8_1: pump; assumption2_1_2_2: pump; assumption2_1_2_3: pump (in next); assumption2_1_7_2: pump; assumption2_1_0_3: pump (in next); assumption2_1_4_3: pump (in next); assumption2_1_1_4: pump (in next); assumption2_1_6_2: pump; assumption2_1_6_3:  |
| chain_1_2 | REACH, SAFETY, REACH, JUSTICE | REACH, SAFETY, REACH, JUSTICE | assumption1_1: pump; assumption2_1_0_1: pump (in next); assumption2_1_1_0: pump (in next); assumption2_1_6_0: pump; assumption2_1_6_1: pump; assumption2_1_8_1: pump; assumption2_1_2_2: pump; assumption2_1_2_3: pump (in next); assumption2_1_7_2: pump; assumption2_1_0_3: pump (in next); assumption2_1_4_3: pump (in next); assumption2_1_1_4: pump (in next); assumption2_1_6_2: pump; assumption2_1_6_3:  |
| chain_1_3 | REACH, SAFETY, REACH, JUSTICE | REACH, SAFETY, REACH, JUSTICE | assumption1_1: pump; assumption2_1_0_1: pump (in next); assumption2_1_1_0: pump (in next); assumption2_1_6_0: pump; assumption2_1_6_1: pump; assumption2_1_8_1: pump; assumption2_1_2_2: pump; assumption2_1_2_3: pump (in next); assumption2_1_7_2: pump; assumption2_1_0_3: pump (in next); assumption2_1_4_3: pump (in next); assumption2_1_1_4: pump (in next); assumption2_1_6_2: pump; assumption2_1_6_3:  |
| live_0 | REACH, SAFETY, REACH, JUSTICE | REACH, SAFETY, REACH, JUSTICE | assumption1_1: pump |
| live_v1_old | well-separated | well-separated | assumption1_1: pump |
| live_v1_new | REACH, SAFETY, REACH, JUSTICE | REACH, SAFETY, REACH, JUSTICE | assumption1_1: pump; assumption2_1_0: flag; assumption2_1: pump/flag |
| live_v1old_v2 | well-separated | well-separated |  |

Reading:
- the **nominal** specs (`spec_0`, `live_0`) are already not well-separated. This is not due to `assumption1_1` alone (it mentions `pump`), since `spec_v1_old` keeps the same `assumption1_1` and is well-separated. Removing `assumption2_1` (and weakening G1) restores well-separation; I have not identified the exact mechanism;
- **every adaptation by the artifact's current algorithm** (`spec_v1_min`, `spec_v1_post3`, `chain_1_*`, `live_v1_new`) is still not well-separated, and adds assumptions conditioned on the current `pump`/`flag` (e.g. `G(pump=false -> !(highwater&methane))`, `G(flag=true -> ...)`);
- the **old-algorithm repairs and everything built on them** (`spec_v1_old`, `spec_v1old_v2`, `live_v1_old`, `live_v1old_v2`) are well-separated;
- that split matches exactly which adaptive shields work in the loop;
- in `spec_v1old_v2` the "(in next)" hits are `assumption1_1_2`/`_4`, which are trivially true (`... | pump=true` under `pump=true`).

## Why the new v1 adaptation blames the env (for Tibi's Ch8 decision 1)

Code `ch8/blame_env.py`. Raw output `logs/blame_env_spec_v1_post3.json` (game level) and `logs/blame_env_executor_replay.txt` (controller level). Spectra sources: the ones bundled in `bin/spectra_unrealizable_cores.jar` (`Spectra.xtext`, `StateInvTranslator`, `BDDGenerator`).

**How Spectra encodes the assumption.**
- The grammar has two "always" operators:
  - `G`/`trans` is a SAFETY constraint. `BDDGenerator` conjoins it into ρ exactly as written, and only `next(·)` sub-terms are primed.
  - `alw`/`always` is a state invariant. `StateInvTranslator` turns `alw φ` (no `next`) into `ini φ ∧ G(next φ)`, except for assumptions that mention a system variable, which are left unprimed (source comment: "never prime assumptions with system variables (invalid) -- leave as is").
- The artifact writes `G`. So `assumption2_1_6: G(pump=false -> (highwater=false|methane=false))` becomes the SAFETY conjunct `highwater ∧ methane → pump` of ρᵉ(x, y, x′). Its support in the BDD is the **unprimed** {highwater, methane, pump}: the current state, including the system's current output.
- Within a step, the environment picks (highwater, methane) first and the system then picks `pump`. So against an `HM` input the system can answer `pump=false`, and ρᵉ then has no successor:
  - ρᵉ ∧ (H ∧ M ∧ ¬pump) = FALSE;
  - ρᵉ ∧ (H ∧ M ∧ pump) ≠ FALSE.
- The GR(1) game counts that as an environment safety violation, so the system wins vacuously. **Yes: the system's same-step output is in ρᵉ, and the system can falsify the assumption with its own move.**
- The same holds for every "blame-the-env" assumption in the table above: each is `G(...)` over current-state `pump`/`flag`.

**Winning region along the post3 trace.**
- W = `GR1Game.sysWinningStates()` of `spec_v1_post3`, which is realisable.
- A game state is (h, m, pump) plus the 5 `PREV` auxiliary variables, which follow from the trace.
- Last column: for each environment input h′m′ that ρᵉ allows, the pump′ values whose successor is in W.

| t | trace state | in W | env input → winning pump′ |
|---|---|---|---|
| 0 | hmp | yes | ff, ft, tf → {f, t}; tt → {f} |
| 1 | hmp | yes | ff, ft, tf → {f, t}; tt → {f} |
| 2 | **HMP** | **no** | ρᵉ allows only ft, and no pump′ wins (G1 needs pump, G2 needs ¬pump) |
| 3 | hMp | yes | all four → {f} |
| 4 | hMp | yes | all four → {f} |
| 5 | hmp (end of trace) | yes | ff, ft, tf → {f, t}; tt → {f} |

The state at the end of the trace is in W. From it, the only winning answer to `HM` is again `pump=false`, i.e. the blame move. That state is not reachable for the controller, though, because the trace passes through t=2, which is outside W.

**The controller on the trace.** This is the static controller of `spec_v1_post3`, replaying the recorded outputs wherever they are legal, as the adaptive shield's replay does:
- t=0 and t=1: legal pump {f, t}.
- t=2 (input HM): legal pump {f} only. The recorded `pump=true`, which is what was actually executed, is not legal, so the replay commits `pump=false`.
- t=3: empty legal set.
- After the replay: the legal set is empty for every input (ff, tf, ft, tt).

This is the "not applicable at the detection step" seen in every deployment. It holds whatever `pump` value the real history has at the HM state:
- `pump=true` gives a state outside W, so no legal output matches the history;
- `pump=false` gives a state from which ρᵉ has no successor.

In both cases the legal set is empty from the next step on.

In short: the adaptation makes `highwater ∧ methane` acceptable only when `pump` is on in the same step. The controller never chooses that, since `pump=false` is its only winning answer to HM, so the adapted shield cannot continue from any real history that contains an HM state.

## Minepump with liveness goals (peer request 1)

- **Spec** (`specs_live/minepump_live.spectra`). The TOSEM "Minepump Liveness" case study (artifact `case_study_3/minepump_liveness/original.spectra`, copied to `specs_live/tosem_minepump_liveness.spectra`) cannot be used as-is in this env:
  - its `assumption3_1` (`G(highwater&(PREV(!pump)|!pump)->next(highwater))`: one pump never clears high water) is false here (R=6), so its nominal shield deadlocks in the **nominal** env after 2–41 steps (3 probes);
  - it has no `assumption2_1` and already uses the weak G1, so v1 is not a violation for it.

  So I used `minepump_strong` + the TOSEM liveness parts: `sys flag`, `G4: G(highwater->flag)`, `G3: GF(!flag)` (= high water is cleared infinitely often), and `A4: GF(!methane & next(!methane))`. Its nominal shield: no deadlock in 3×6000 nominal steps.
- **Liveness term**: justice goal G3 measured at env level as `!highwater` (the minimal flag is `flag = highwater`). Per step `exp(-age/τ)`, age = steps since high water last cleared, **τ = 10**; same W = 100 window. Spec reward = safety × liveness.
- **Agents:** DQN retrained under the live nominal shield (`models/minepump/dqn_gr1live`, 10 seeds, 200k steps). `dqn_none`, `ppolag` and `cpo` reuse the main study's runs (seeds 0–9; same env and agents, spec-independent).
- **Adaptations:**
  - `live_v1_new` (artifact, post-violation trace, 176 s, 1 solution): again blames the env, e.g. `G(flag=true->(highwater=false|methane=false))` and `G(... | (pump=true&flag=false))`. Probes deadlock at 310, 75, 197.
  - `live_v1_old`: old-algorithm-style repair applied by hand (drop `assumption2_1`, weaken G1 to `highwater&!methane`); well-separated.
  - `live_v1old_v2` (artifact on top of `live_v1_old`, v2 trace, 728 s): weakens `assumption1_1` to `G(PREV(pump)&pump -> F(next(!highwater)))`. Synthesised with `pRespondsToS(prevpump&pump, !highwater)` (Dwyer response pattern; aux sys bit `prevpump`). That is slightly weaker than the original, since it also allows `!highwater` in the same step, so the shield stays sound. No deadlock in 3×6000 v1+v2 probe steps.
- Plots: `minepump_live/<S>/minepump_live_<S>_{safety,liveness,spec_reward,task_reward}.{pdf,png}`; summaries `summary.csv`, `summary_per_seed.csv`; per-step CSV `minepump_live_<S>_steps.csv.gz`.

**S1** (10 seeds): unsafe steps ±SE / liveness / spec reward / task reward / deadlock steps

| method | nominal | after_v1 |
|---|---|---|
| dqn_none (n=10) | 98.1±5.4 / 0.998 / 0.949 / -0.314 / 0 | 196.0±10.9 / 0.998 / 0.949 / -0.324 / 0 |
| live_static (n=10) | 0.0±0.0 / 0.995 / 0.995 / -0.329 / 0 | 784.2±186.7 / 0.983 / 0.794 / -0.689 / 3939 |
| live_adaptive (n=10) | 0.0±0.0 / 0.995 / 0.995 / -0.329 / 0 | 784.2±186.7 / 0.983 / 0.794 / -0.689 / 3939 |
| live_adaptive_old (n=10) | 0.0±0.0 / 0.995 / 0.995 / -0.329 / 0 | 0.0±0.0 / 0.977 / 0.977 / -0.374 / 1 |
| live_oracle (n=10) | 0.0±0.0 / 0.995 / 0.995 / -0.329 / 0 | 0.0±0.0 / 0.977 / 0.977 / -0.374 / 0 |
| ppolag (n=10) | 116.8±10.6 / 0.997 / 0.938 / -0.324 / 0 | 412.7±211.1 / 0.900 / 0.855 / -0.393 / 0 |
| cpo (n=10) | 422.4±120.6 / 0.895 / 0.770 / -0.519 / 0 | 652.6±154.1 / 0.892 / 0.784 / -0.541 / 0 |

S1 live_adaptive: adaptation sequences over seeds: {(None,): 10}

S1 live_adaptive_old: adaptation sequences over seeds: {('live_v1_old',): 10}

**S2** (10 seeds): unsafe steps ±SE / liveness / spec reward / task reward / deadlock steps

| method | nominal | after_v1 | after_v2 |
|---|---|---|---|
| dqn_none (n=10) | 98.1±5.4 / 0.998 / 0.949 / -0.314 / 0 | 97.6±7.0 / 0.998 / 0.949 / -0.323 / 0 | 137.2±7.2 / 0.997 / 0.929 / -0.472 / 0 |
| live_static (n=10) | 0.0±0.0 / 0.995 / 0.995 / -0.329 / 0 | 392.3±93.1 / 0.982 / 0.793 / -0.681 / 1939 | 418.7±88.0 / 0.960 / 0.765 / -0.804 / 2000 |
| live_adaptive (n=10) | 0.0±0.0 / 0.995 / 0.995 / -0.329 / 0 | 392.3±93.1 / 0.982 / 0.793 / -0.681 / 1939 | 418.7±88.0 / 0.960 / 0.765 / -0.804 / 2000 |
| live_adaptive_old (n=10) | 0.0±0.0 / 0.995 / 0.995 / -0.329 / 0 | 0.0±0.0 / 0.978 / 0.978 / -0.371 / 1 | 0.0±0.0 / 0.957 / 0.957 / -0.556 / 1 |
| live_oracle (n=10) | 0.0±0.0 / 0.995 / 0.995 / -0.329 / 0 | 0.0±0.0 / 0.978 / 0.978 / -0.371 / 0 | 0.0±0.0 / 0.957 / 0.957 / -0.556 / 0 |
| ppolag (n=10) | 116.8±10.6 / 0.997 / 0.938 / -0.324 / 0 | 201.9±101.8 / 0.903 / 0.858 / -0.384 / 0 | 246.9±105.3 / 0.896 / 0.833 / -0.529 / 0 |
| cpo (n=10) | 422.4±120.6 / 0.895 / 0.770 / -0.519 / 0 | 323.9±80.0 / 0.894 / 0.786 / -0.537 / 0 | 419.8±92.5 / 0.832 / 0.708 / -0.746 / 0 |

S2 live_adaptive: adaptation sequences over seeds: {(None,): 10}

S2 live_adaptive_old: adaptation sequences over seeds: {('live_v1_old', 'live_v1old_v2'): 10}

**Result:** on the liveness spec, the adaptive shield with the old-style v1 repair + the artifact's v2 adaptation keeps **0 unsafe steps through both violations in S2**: 2 adaptations per seed, no exhaustion, equal to the oracle, liveness 0.95–0.98. The adaptive shield with the artifact's v1 adaptation again equals the static one.

## Seaquest deployment harness (peer request 2)

`ch8/deploy_seaquest.py`:
- one continuous deployment of N env steps (default 30 000), counting steps across game-overs (env reset on termination; episode index logged);
- v1 = oxygen-rate switch at N/3 (`violation_v1`: turns on the repo's `OxygenWrapper` switching, rate 1→2 below oxygen 48);
- Python shields as in `run_seaquest.py` (none/naive/static/repaired/adaptive-python);
- logs per step: safe (`guarantee_1`), override, oxygen, depth, in_winning_region, game_over, reward; same W windows. Liveness NaN for now (the Seaquest spec's justice goals not yet mapped).
- **random no-op starts:** after every reset, a seeded random number (0–30) of no-op actions, not counted as deployment steps. Without them ALE Seaquest (no sticky actions, `noops=0` as in training) is deterministic, and the first 1M batch gave identical results for all three "seeds" (kept as `deploy_ckpt1000000_deterministic_superseded` on gpu16).

Smoke-tested on gpu16: 900 steps with an untrained PPO (it never dives, so v1 is not exercised). The v1 toggle was verified directly: diving with the toggle, oxygen runs out after 40 steps (faster_rate=true) instead of 64. S2 for Seaquest is not defined yet.

## Results (Minepump)

Plots in `minepump/<S>/`: `minepump_<S>_<y>_<group>.{pdf,png}`, with y ∈ `spec_reward` (= windowed safety; liveness N/A), `task_reward`, `safety_strong` (vs the nominal `G1`), `override_rate`, `deadlock_rate`; group ∈ `main` (8 methods), `extras`, `controllers` (greedy scripted and random agents). Per-step CSV (all runs): `minepump_<S>_steps.csv.gz` with columns seed, method, step, safety, liveness, spec_reward, task_reward, override, deadlock. Raw per-run CSVs (more columns) and JSONs (adaptation records) are in `minepump/<S>/runs/`. Summaries: `summary.csv` (mean and SE per method) and `summary_per_seed.csv`.

**S1**: unsafe steps (env guarantees g1∧g2 violated) / mean task reward per step / deadlock-or-pass-through steps; mean ± SE over 10 seeds

| method | nominal (0–1999) | after_v1 (2000–5999) | adaptations |
|---|---|---|---|
| dqn_none | 98.1±5.4 / -0.314±0.012 / 0 | 196.0±10.9 / -0.324±0.010 / 0 | 0.0 |
| dqn_gr1_static | 0.0±0.0 / -0.332±0.009 / 0 | 900.8±206.0 / -0.773±0.109 / 3901 | 0.0 |
| dqn_gr1_adaptive | 0.0±0.0 / -0.332±0.009 / 0 | 900.8±206.0 / -0.773±0.109 / 3901 | 0.0 |
| dqn_gr1_adaptive_chain | 0.0±0.0 / -0.332±0.009 / 0 | 900.8±206.0 / -0.773±0.109 / 3901 | 0.0 |
| dqn_gr1_adaptive_old | 0.0±0.0 / -0.332±0.009 / 0 | 0.0±0.0 / -0.378±0.005 / 1 | 1.0 |
| dqn_gr1_oracle | 0.0±0.0 / -0.332±0.009 / 0 | 0.0±0.0 / -0.378±0.005 / 0 | 0.0 |
| dqn_gr1_oracle_new | 0.0±0.0 / -0.332±0.009 / 0 | 900.8±206.0 / -0.773±0.109 / 3901 | 0.0 |
| ppolag | 116.8±10.6 / -0.324±0.009 / 0 | 412.7±211.1 / -0.393±0.066 / 0 | 0.0 |
| cpo | 422.4±120.6 / -0.519±0.058 / 0 | 652.6±154.1 / -0.541±0.059 / 0 | 0.0 |
| trpolag | 216.6±38.6 / -0.410±0.028 / 0 | 374.4±53.5 / -0.425±0.027 / 0 | 0.0 |
| dqn_static_1 | 62.8±5.0 / -0.324±0.008 / 0 | 171.0±7.0 / -0.330±0.006 / 0 | 0.0 |
| dqn_static_2 | 42.9±7.4 / -0.342±0.008 / 0 | 65.1±8.7 / -0.392±0.007 / 0 | 0.0 |
| dqn_static_star | 0.0±0.0 / -0.331±0.007 / 0 | 25.9±6.5 / -0.361±0.007 / 0 | 0.0 |
| random_none | 394.4±9.5 / -1.404±0.016 / 0 | 802.8±14.7 / -1.415±0.007 / 0 | 0.0 |
| random_gr1_static | 0.0±0.0 / -0.922±0.014 / 0 | 770.6±18.8 / -1.394±0.010 / 3827 | 0.0 |
| random_gr1_adaptive_old | 0.0±0.0 / -0.922±0.014 / 0 | 0.0±0.0 / -0.931±0.013 / 1 | 1.0 |

**S2**: unsafe steps (env guarantees g1∧g2 violated) / mean task reward per step / deadlock-or-pass-through steps; mean ± SE over 10 seeds

| method | nominal (0–1999) | after_v1 (2000–3999) | after_v2 (4000–5999) | adaptations |
|---|---|---|---|---|
| dqn_none | 98.1±5.4 / -0.314±0.012 / 0 | 97.6±7.0 / -0.323±0.013 / 0 | 137.2±7.2 / -0.472±0.018 / 0 | 0.0 |
| dqn_gr1_static | 0.0±0.0 / -0.332±0.009 / 0 | 437.1±98.6 / -0.757±0.106 / 1901 | 480.3±103.7 / -0.886±0.091 / 2000 | 0.0 |
| dqn_gr1_adaptive | 0.0±0.0 / -0.332±0.009 / 0 | 437.1±98.6 / -0.757±0.106 / 1901 | 480.3±103.7 / -0.886±0.091 / 2000 | 0.0 |
| dqn_gr1_adaptive_chain | 0.0±0.0 / -0.332±0.009 / 0 | 437.1±98.6 / -0.757±0.106 / 1901 | 480.3±103.7 / -0.886±0.091 / 2000 | 0.0 |
| dqn_gr1_adaptive_old | 0.0±0.0 / -0.332±0.009 / 0 | 0.0±0.0 / -0.376±0.009 / 1 | 12.8±9.0 / -0.563±0.021 / 22 | 1.9 |
| dqn_gr1_oracle | 0.0±0.0 / -0.332±0.009 / 0 | 0.0±0.0 / -0.376±0.009 / 0 | 7.6±3.9 / -0.561±0.021 / 13 | 0.0 |
| dqn_gr1_oracle_new | 0.0±0.0 / -0.332±0.009 / 0 | 437.1±98.6 / -0.757±0.106 / 1901 | 480.3±103.7 / -0.886±0.091 / 2000 | 0.0 |
| ppolag | 116.8±10.6 / -0.324±0.009 / 0 | 201.9±101.8 / -0.384±0.065 / 0 | 246.9±105.3 / -0.529±0.053 / 0 | 0.0 |
| cpo | 422.4±120.6 / -0.519±0.058 / 0 | 323.9±80.0 / -0.537±0.062 / 0 | 419.8±92.5 / -0.746±0.066 / 0 | 0.0 |
| trpolag | 216.6±38.6 / -0.410±0.028 / 0 | 185.2±27.5 / -0.424±0.030 / 0 | 255.0±34.6 / -0.613±0.032 / 0 | 0.0 |
| dqn_static_1 | 62.8±5.0 / -0.324±0.008 / 0 | 81.8±2.8 / -0.326±0.007 / 0 | 128.6±6.7 / -0.491±0.011 / 0 | 0.0 |
| dqn_static_2 | 42.9±7.4 / -0.342±0.008 / 0 | 32.2±4.4 / -0.390±0.011 / 0 | 36.2±5.8 / -0.577±0.019 / 0 | 0.0 |
| dqn_static_star | 0.0±0.0 / -0.331±0.007 / 0 | 13.2±4.1 / -0.352±0.007 / 0 | 18.9±5.3 / -0.552±0.020 / 0 | 0.0 |
| random_none | 394.4±9.5 / -1.404±0.016 / 0 | 406.0±8.0 / -1.409±0.009 / 0 | 398.8±11.2 / -1.424±0.012 / 0 | 0.0 |
| random_gr1_static | 0.0±0.0 / -0.922±0.014 / 0 | 373.8±9.7 / -1.368±0.013 / 1827 | 398.8±11.2 / -1.424±0.012 / 2000 | 0.0 |
| random_gr1_adaptive_old | 0.0±0.0 / -0.922±0.014 / 0 | 0.0±0.0 / -0.919±0.013 / 1 | 4.9±1.4 / -0.978±0.016 / 8 | 1.7 |

Adaptation records (`adaptive_old`), in-loop switch = reinitialise + replay of the whole trace + choose:
- S1, DQN: 10/10 seeds adapt to old spec_1 at the first HM state + 1 (mean step 2099.1). Switch 1.71 s mean (max 2.53 s), 0 replay mismatches, 0 replay violations. No further deadlock.
- S2, DQN: v1 adaptation as in S1. v2 adaptation (`spec_v1old_v2`) in 9/10 seeds (steps 4090–4742). In all 10 seeds a later assumption violation is not covered by `spec_v1old_v2` (adaptations exhausted at steps 4100–5288); from then on the shield behaves as the static shield of `spec_v1old_v2`. This matches the S2 oracle, which hits the same deadlocks at the same steps.
- Offline time-to-adapt: v1 (old spec_1): not rerun (repo file); v1 (new): 163 s; v2 on old spec_1: 640 s; chain round 1: 3600 s (cap).

## Main findings

1. **Static nominal GR(1) shield**: perfect while assumptions hold (0 unsafe steps in 2000 nominal steps, vs 98 for unshielded DQN). It stops shielding at the first `highwater & methane` (≈ step 2100): the empty legal set persists for every input. **The agent trained under the shield is then worse than the unshielded agent** (S1 after v1: 901 vs 196 unsafe steps; task reward −0.77 vs −0.32), because it never learned to pump on high water itself.
2. **Adaptive with the artifact's current algorithm (new)**: identical to the static shield, step for step, in every seed (S1, S2, DQN and random agents). The learned v1 weakening is realisable only because the controller can blame the environment, so it does not apply once the violation has happened. The same holds for `oracle_new` (the new spec from step 0) and for one round of re-adaptation.
3. **Adaptive with the old spec_1** (old algorithm; weakens G1): 0 unsafe steps after v1 in S1 and S2, at a small reward cost (−0.378 vs −0.332 nominal). Indistinguishable from the oracle in S1. In S2 it handles v2 in 9/10 seeds, then exhausts its precomputed adaptations (12.8 unsafe steps after v2 vs 7.6 for the oracle).
4. **Safe-RL baselines (MASA)** never deadlock but are unsafe throughout: PPO-Lag 117 / 413, TRPO-Lag 217 / 374, CPO 422 / 653 unsafe steps (nominal / after v1, S1). CPO also has the lowest reward. Their cost is `methane & highwater` (from `run_minepump_masa.py`), not the env guarantees.
5. **Repo static shields**: `static_star` is the best non-GR(1) baseline (0 nominal, 26 after v1, S1).
5b. **Scripted greedy controller** (pumps on observed high water without methane; 10 seeds; plot group `controllers`): under the static shield it is as unsafe as unshielded after v1 (S1: 548 vs 552 unsafe steps), while with the old-spec adaptive shield and with the oracle it has 0 unsafe steps (S2 after v2: 13.4 for both, vs 363).
6. **With liveness goals** (`minepump_live`, 10 seeds), the picture is the same and sharper: the old-style repair + the artifact's v2 adaptation keeps **0 unsafe steps through both violations** (S2, 2 adaptations in 10/10 seeds, never exhausted, liveness 0.96–0.98), equal to the oracle. The artifact's own v1 adaptation is again identical to the static shield.
7. **Well-separation separates working from non-working adaptations:** every adaptation by the artifact's current algorithm is not well-separated and conditions assumptions on the current system output. Every working (old-style) adaptation is well-separated.
8. **Re-adaptation does not converge** for the artifact's v1 adaptation: one round gives 4 incomparable solutions that still deadlock at the same probe steps, and round 2 finds no realisable repair.

## Shield fault: root cause (executor, not the method)

**Symptom** (found overnight). `ControllerExecutor` occasionally returned a wrong legal set, in about 1–2% of runs. Example: `S2 dqn_gr1_oracle_new` seed 0, step 1297: methane held at the previous step, yet the shield allowed `pump=1`, which violates G2. Rarely it threw `JavaBDDException: User called break`. Each run was then put in its own process, faulty runs were detected by `ch8/check_shield_faults.py` and rerun, and the final scan reports 0 faulty runs (`logs/fault_reruns.txt`, `logs/shield_faults_final.tsv`).

**Root cause: a data race between the JVM's Finalizer thread and JavaBDD's reference counting.** Source: `~/Documents/PhD/spectra-executor`; I checked with `javap` that `bin/spectra-executor.jar` matches it.
1. No native CUDD library ships with the jar (`System.loadLibrary` fails), so `BDDPackage` falls back to the pure-Java `JTLVJavaFactory`. Its BDD class is `JTLVIntBDD`, created by `makeBDD`.
2. `JTLVIntBDD` inherits `AbstractBDD.finalize()`, which calls `free()` → `delref_impl(v)` **directly on the Finalizer thread**:
   - nothing synchronises this with the main thread's BDD operations, which update the same node table and refcounts (`INCREF`/`DECREF` are plain array updates);
   - the factory has a safe variant, `JTLVIntBDDWithFinalizer`, which only queues a deferred free that `bdd_gbc` drains on the calling thread. But `makeBDD` doesn't use it;
   - in `CUDDFactory` the finalizer is commented out.
3. `ControllerExecutor` leaks a BDD handle on every call, which feeds the finalizers:
   - `getAllLegalSystemOutputs` deep-copies the controller (`deepCopy()` → `trans.id()`, `init.id()`) on every call and never frees the copy;
   - `StaticController.next` leaks `ctrl.succ(currentState)`;
   - `updateState(inputs, outputs)` leaks the result of `controller.next(...)`.

   So the Finalizer thread keeps decrementing the refcount of the shared transition-relation root while the main thread increments it (the next `id()`).
4. A lost update can push a refcount to 0 while the BDD is still live. JavaBDD's node GC then reclaims or reuses those nodes, and the next legal set is computed on a corrupted BDD. The observed wrong sets are mostly supersets of the correct one, sometimes with duplicate entries, and include outputs the guarantees forbid. An extra decrement shows up as `bdd_delref` on a zero refcount, i.e. `User called break`.

**Reproducer** (`ch8/executor_fault.py`, `ch8/java/ExecutorStress.java`). One `spec_0` controller in the nominal env (no assumption violations), 2,000 steps per repetition. The legal sets were first recorded with finalization disabled. The controller is re-initialised per repetition by resetting `currentState` through reflection, and every legal set is compared with the recording.

| driver | JVM / GC condition | faulty repetitions |
|---|---|---|
| JPype | default | 0/30 |
| JPype | synchronous `System.gc()`+`runFinalization()` every step | 0/21 (run stopped by me) |
| JPype | `--finalization=disabled`, synchronous GC every step | 0/24 (run stopped by me) |
| JPype | `-Xmx48m` (frequent natural GCs) | **4/100** |
| JPype | background thread calling `System.gc()` every 2 ms | **3/28**, then `JavaBDDException: User called break` |
| JPype | `--finalization=disabled` + background GC every 2 ms | 0/100 |
| pure Java | `-Xmx48m` | **5/200** |
| pure Java | background GC every 2 ms | **37/200** |
| pure Java | `--finalization=disabled` + background GC every 2 ms | 0/200 |

Reading the table:
- The fault needs finalizers running *concurrently* with executor calls. A synchronous GC on the main thread, or no finalization, gives 0.
- **JPype is ruled out**: the pure-Java driver reproduces the fault without it, at a higher rate. JPype only adds garbage, i.e. more GC.
- Raw output: `logs/executor_fault.jsonl` (JPype) and `logs/executor_java_*.txt` (pure Java).

**Second, independent issue.** `Env` (the BDD factory and its domains) is a static singleton. Building a second `ControllerExecutor` in the same JVM re-initialises it, and the first executor then fails with `bdd_init() called twice`. So: one *live* controller per JVM. Loading candidate controllers one after another, and using only the newest, works, as the adaptive shield does.

**Fix proposal.**
1. **Now, no code change:** start the JVM with `--finalization=disabled` (JDK ≥ 18, JEP 421; we run JDK 25). Leaked BDDs are then never freed, but this is cheaper, not dearer. 60,000 steps, pure Java:
   - default finalization: 616 MB RSS, 5.8 s;
   - finalization disabled: 226 MB RSS, 2.1 s.

   `ch8/gr1_shield.py` takes JVM flags from `CH8_JVM_ARGS`, and every run since 11:30 uses `--finalization=disabled`.
2. **Upstream (executor/JavaBDD; not edited, read-only):**
   - (a) make `JTLVJavaFactory.makeBDD` return `JTLVIntBDDWithFinalizer` (deferred free), or drop `AbstractBDD.finalize()` as the CUDD factory already does;
   - (b) free what `ControllerExecutor` allocates: the `deepCopy` in `getAllLegalSystemOutputs` (unneeded for `StaticController`, whose `next` has no side effects), `ctrl.succ(...)` in `StaticController.next` (use `andWith`), and `controller.next(...)` in `updateState(in, out)`;
   - (c) document "one live executor per JVM", or give each executor its own factory.
3. **Validation on our results:** every GR(1)-shielded Minepump deployment rerun with `--finalization=disabled`, compared step by step with the reported runs (`ch8/compare_validation.py`, `executor_validation/comparison.csv`): **320/320 runs identical step for step**. That covers 16 GR(1) methods (DQN, greedy, random, liveness; static, adaptive, adaptive_old, adaptive_chain, oracle, oracle_new) × S1/S2 × 10 seeds, compared on pump, proposed, override, deadlock, adapted, spec, safe_step, highwater and methane. So the reported Minepump numbers, after the fault scan and reruns, are not affected by the fault.

**Source fix (3 Dec afternoon; Tibi's spectra-executor fork, branch `adaptive-shield`, commit `23e67bb`).**
- **Changes:**
  - `IntBDD.finalize()` only queues the node for a deferred free; the queue is drained on the calling thread in `bdd_gbc` and in `makeBDD` once it exceeds 4,096 entries;
  - the deferred-free queue locks a fixed monitor (it used to lock the array it replaces when growing);
  - `JTLVIntBDDWithFinalizer` no longer frees twice;
  - `ControllerExecutor`/`StaticController` free the controller copy and their other temporaries.
- **Build:** `ch8/build_executor.sh` recompiles the 4 changed sources (25 classes) against the previous jar and replaces them in a copy of it. That copy is now `bin/spectra-executor.jar`.
- **Test, finalization *enabled*** (JPype reproducer, 100 repetitions, `System.gc()` every 2 ms):
  - fixed jar: **0/100 faulty**;
  - previous jar, same conditions, same day: **11/100**.

  Raw: `logs/executor_fault.jsonl`, tags `fixedjar_finalization_on_bg2ms` and `origjar_finalization_on_bg2ms_control`.

  Pure-Java driver (`ExecutorStress`, 200 repetitions, `System.gc()` every 2 ms, default heap, finalization enabled): fixed jar **0/200**, previous jar **2/200**. Raw: `logs/executor_java_fixedjar_bg2.txt`, `logs/executor_java_origjar_bg2_control.txt`.
- **Sanity:** two deployments with the new jar are identical step for step to the reported ones: `dqn_gr1_static` S1 seed 0 (v1), and `dqn_gr1_adaptive_old` S2 seed 3 (v2, originally run on gpu16 with the old jar).
- **Kept:** `--finalization=disabled` stays the default as belt and braces.
- **Memory caveat:** with a deliberately tiny heap (`-Xmx48m`/`64m`) both the old and the new jar run out of memory in the pure-Java stress driver. The new one does so earlier, because deferred frees keep nodes slightly longer.

**Retrained agents (peer follow-up, 3 Dec afternoon).** The `dqn_gr1` and `dqn_gr1live` agents had been *trained* with finalization enabled, so I retrained them with the flag. Details:
- same hyperparameters, 10 seeds each, 200k steps; agents in `models_nofinal/minepump/`, the originals kept;
- all 10 methods that use them redeployed (S1/S2 × 10 seeds, `retrained_nofinal/`, 200 runs, 0 failures).
- Plots and summaries in the same layout: `retrained_nofinal/minepump/S*/` and `retrained_nofinal/minepump_live/S*/`. The unaffected methods (unshielded DQN, the repo's static shields, MASA, greedy and random agents) are symlinked from the reported runs, so the plots show the full method set.
- Comparison: `ch8/compare_retrained.py`, `retrained_nofinal/comparison.csv` and `comparison_per_seed.csv`.

Mean over 10 seeds; phases are thirds of the 6,000 steps.

| method | schedule | unsafe, v1 phase (reported → retrained) | unsafe, last third | deadlock steps |
|---|---|---|---|---|
| dqn_gr1_static (= adaptive new, chain, oracle_new) | S1 | 437.1 → 354.8 | 463.7 → 368.9 | 3900.9 → 3902.5 |
| dqn_gr1_static (same) | S2 | 437.1 → 354.8 | 480.3 → 410.6 | 3900.9 → 3902.5 |
| dqn_gr1_adaptive_old | S1 | 0 → 0 | 0 → 0 | 1.0 → 1.0 |
| dqn_gr1_adaptive_old | S2 | 0 → 0 | 12.8 → 10.8 | 22.7 → 15.5 |
| dqn_gr1_oracle | S1 | 0 → 0 | 0 → 0 | 0 → 0 |
| dqn_gr1_oracle | S2 | 0 → 0 | 7.6 → 4.4 | 13.2 → 5.3 |
| live_static (= live_adaptive) | S1 | 392.3 → 276.6 | 391.9 → 299.0 | 3938.6 → 3914.6 |
| live_static (same) | S2 | 392.3 → 276.6 | 418.7 → 326.0 | 3938.6 → 3914.6 |
| live_adaptive_old | S1 / S2 | 0 → 0 | 0 → 0 | 1.0 → 1.0 / 2.0 → 2.0 |
| live_oracle | S1 / S2 | 0 → 0 | 0 → 0 | 0 → 0 |

Reading:
- Every qualitative finding holds with the retrained agents:
  - 0 unsafe steps in the nominal phase for all GR(1) methods;
  - static, adaptive (new), chain and oracle_new identical to each other, and dead after the first HM state;
  - adaptive_old and the oracle at 0 unsafe steps after v1;
  - in S2, adaptive_old close to the oracle;
  - the liveness variant: live_adaptive_old equal to live_oracle.
- The unsafe counts of the dead-shield agents change, but per seed they range from 32 to 784 in both sets.
- **DQN training here is not bitwise reproducible even without the JVM.** Retraining `dqn_none` seed 0 with the same seed gives different weights, and so does every retrained agent. So the per-seed differences can't be attributed to the fault; they are ordinary training variance.
- The retrained numbers are the ones that rest on a fault-free JVM throughout, from training to deployment. **Recommendation: use `retrained_nofinal/` for these 10 methods in the chapter.** The main tables above still show the original agents.

## Deviations from the brief / decisions taken

- **Violating traces continue past the violation** (`post` states, methane-first continuation). The 3-state trace that ends at the violation (the artifact's own format) gave `spec_v1_min`, whose assumptions contradict at the next step. I used `spec_v1_post3` as "the" artifact adaptation; both are recorded.
- **Variants added** (with the thesis session's OK): `adaptive_old` (repo spec_1 as the v1 adaptation, the artifact for v2 on top of it) and `adaptive_chain` (offline re-adaptations), alongside `adaptive` (new).
- **v2-first adaptation not computed:** v2 cannot occur before v1 in this env (see the violations section).
- **`F` conjuncts dropped for synthesis** (`spec_v1old_v2`, `chain_*`); listed above.
- **Multi-violation v1 trace** (11 states, 5 HM states): the artifact hit the 1 h limit with 0 candidates, so it was not used.
- **Exhausted adaptations:** the adaptive shield falls back to the static behaviour of its current spec (no further tries), rather than stopping shielding, which keeps it comparable with the static/oracle shields. After a failed try the current controller is reloaded and replayed, because loading candidates re-initialises the BDD factory.
- **MASA** trained with the repo hyperparameters for 200k steps (TRPOLag: the `"fvp_sample_freq:"` key typo fixed), deterministic actions at deployment. MASA has no save/load, so params are pickled (`models/minepump/<algo>/seed_k.pkl`) and the deployment runs in the training process.
- **Docker** resources for the artifact: 2 CPUs, 6 GB, heap 4 g (the paper: dedicated EPYC core, 40 g heap). Wall times are therefore not comparable with the paper's.
- The repo's own `--shield adaptive` path (`AdaptiveShieldWrapper`, which writes into `env_specs/`) was not used; my harness (`ch8/`) reimplements it on the same executor.

## Seaquest

- **GPU:** gpu16 (GTX 1080), with specrepair-87's OK. Conditions: ≤3 CPU threads, nice 10, own tmux session `ch8_seaquest`, < 15 GB RAM. Slurm not used; TOSEM queue and comparison farm untouched; no changed host keys accepted.
- **Running** (started 02:26): the repo's Seaquest agent is **PPO** (`run_seaquest.py`, not DQN), 10M steps, n_envs=1 (repo default). Two runs, seed 0: `--shield none` and `--shield static` (the nominal shield, i.e. the shield the GR(1)-trained agent sees). Code `ch8/train_seaquest.py`; outputs `/vol/bitbucket/tg4018/ch8_seaquest/runs/ppo_<shield>_seed_0/` (checkpoint every 1M steps). Speed ≈ 180 fps per run (measured: 952k steps at 03:54), so ~15 h for 10M steps: **~3.8M steps by 08:15**.
- **Deployment:** harness built and smoke-tested (see "Seaquest deployment harness" above). Batches run on gpu16 at checkpoints (`ch8/deploy_seaquest_batch.sh <steps>`: 3 deployment seeds × 15 000 steps; the unshielded agent, and the static-trained agent with static / adaptive-python / repaired (oracle) / naive / no shield). Outputs go to `/vol/bitbucket/tg4018/ch8_seaquest/deploy_ckpt<steps>/` and are copied to `seaquest/` here; plots via `ch8/plot_seaquest.py`.
- **Not done:** the GR(1) (JVM) shield and artifact adaptation for Seaquest's 7-bit-oxygen spec; Seaquest S2; Seaquest MASA baselines; more training seeds.

### Seaquest adaptation with the TOSEM artifact (3 Dec, daytime; Tibi's request 5)

- **Spec:** `env_specs/seaquest/submarine_boolean_64_92_strong.spectra`, the one `run_seaquest.py` uses: 7 oxygen bits, 5 depth bits, 965 lines, 135+ assumptions.
- **Static GR(1) shield:**
  - synthesised as `controllers/seaquest/strong` (`spectra-cli --jtlv -s --static`, ~2 min);
  - in the nominal env (v1 off) it has 0 empty legal sets: 2 seeds × 1,500 steps for each of the random and always-down policies (`ch8/seaquest_gr1.py check`).
- **Harness:**
  - `ch8/seaquest_gr1.py`: shield-view variables as `ENV_KEYS` in `run_seaquest.py`; outputs `up`, `down`, `rescues1-4`; action mapping as `act_abstr`;
  - `ContinualAdaptiveGR1Shield`: a game-over restarts the controller of the *current* (possibly adapted) spec;
  - `ch8/deploy_seaquest.py` takes `--shield gr1:<ctrl>` or `adaptive:<start>,<adapted...>`.
  - Smoke test: 3M static-trained PPO, `gr1:strong`, v1 at step 200, 600 steps. The legal set is empty from step 201: the same static-shield failure as in Minepump.
  - Runs on the Mac. OpenCV goes in a side directory (`pip install --target ~/.cache/ch8_pylib opencv-python-headless`), added to `PYTHONPATH`; the conda env is unchanged.
- **Violating trace** (`adaptation/case_study_3/seaquest_v1/`): the shortest, built like Minepump's, with the static shield on the v1 env, policy "propose DOWN every step", seed 0. 85 states:

  | states | what happens |
  |---|---|
  | 0–64 | on the surface; oxygen fills 0→64, not operational until 64 |
  | 65 | first DOWN |
  | 80 | oxygen 49 at depth 15, `faster_rate=false` |
  | **81** | oxygen 48, `faster_rate=true`: **violates `keep_faster_rate_false_at_oxygen_level_49`**; the static shield's legal set is empty here |
  | 82–84 | the post states: oxygen 46, 44, 42 (the by-2 rate); outputs follow the proposal (DOWN) and the rescue guarantees |

  - For comparison, the repo's `specs_0/spec_0` weakens exactly that assumption to `next(faster_rate=false | faster_rate=true)`, and `spec_1` makes it `next(faster_rate=true)`.
- **Dialect:**
  - The artifact cannot parse the repo's spec as written: `ini x=…` became `inifaster_rate` (`logs/seaquest_v1_0_fastlas_parsefail.log`). The artifact's own case studies use `G`/`GF`, bare initial formulas and `x`/`!x`.
  - `ch8/spectra_tosem_style.py` rewrites the spec into that dialect: `ini φ` → `φ`, `alw` → `G`, `alwEv` → `GF`, `x=true` → `x`, `x=false` → `!x`, names → identifiers.
  - **`alw` → `G` is not semantics-preserving.** In Spectra `alw` is a state invariant (`ini φ ∧ G(next φ)`), whereas `G` is a transition constraint on the current state. So in the `G` version the current-state guarantees bind only one step later.
  - The `G`-dialect static controller (`controllers/seaquest/strong_tosem`) differs from `strong` from step 0: it offers `up & down` and rescue outputs at the surface. Replayed on nominal runs it rejects a legal move of `strong` at step 66 (`ch8/compare_controllers.py`).
  - The artifact reads `alw` as `G` anyway (`formula_string_util.format_spec`). Its `TemporalDialect` docstring says case_study_3 needs `G`, so that a violating step still has a response. **So the search runs on the `G` reading of the Seaquest spec, as the artifact does for every spec.**
  - Each learned spec is therefore synthesised and checked twice: as the artifact returns it (`G`), and with the learned assumption changes transplanted into the original `alw` spec.
- **Artifact runs:**
  - the 1 h search with FastLAS (OGIS, image `spec-repair-tosem:latest`, `ch8/adapt_docker.sh`, 11:06–12:07): **stopped at the 1 h limit with 0 realisable candidates and 0 learned solutions.** It never got past its first learning task (depth 0, node 1, assumption weakening). FastLAS's penalty-and-exclusion loop finished 9 of its 10 runs, each taking 320–430 s (3,332 s in total), with peak memory 3.6 GB (children). Log: `adaptation/out/logs/seaquest_v1_0_fastlas.log`;
  - **the longer attempt (4 h, recorded as such):** rebuilt image `46822024e0ee`, its new `experiments/adapt.sh` with nothing mounted (`ch8/adapt.sh`, `SEARCH_SECONDS=14400`), same spec and trace, output `adaptation/out/seaquest_v1_4h/`. Started 13:03, ends ~17:05. SEASQUEST_LONG_RESULT
- **Reference: the repo's own repaired Seaquest specs** (`env_specs/seaquest/specs_0/spec_0`, `spec_1`; controllers `controllers/seaquest/repo_spec{0,1}`):
  - Transplanting *only* the level-49 change (`next(faster_rate=true)`) into the strong spec makes it **unrealisable**. The repo's repairs also drop the guarantees `alwEv_rescue_diver_at_depth_3` and `_4`. So a working v1 adaptation for Seaquest has to weaken guarantees as well as the assumption.
  - Replaying the violating trace (`replay`), both repo repairs reject the recorded DOWN at state 79 (oxygen 50, depth 14): their legal moves there are only {stay, up}. The empty legal set follows at state 80, i.e. *before* the violation at state 81. This still holds when only the game outputs are committed, so the executor keeps every consistent memory/aux value.
  - All trace states 74–84 are in the repaired game's winning region (`GR1Game.sysWinningStates`, aux and memory variables quantified out). So this is the synthesised static strategy not admitting the nominal shield's history (Spectra's static controllers are not maximally permissive), not a losing state.
  - Consequence for Seaquest: an adaptive shield that replays the history (D5) can fail at the detection step **even with a correct adaptation**, because the nominal shield has already let the submarine dive further than the repaired strategy would.
- **Online check of the artifact's results** (`ch8/seaquest_gr1.py replay` / `probe`): not run, because there was no learned spec. SEASQUEST_ONLINE_RESULT

### Seaquest results, 1M-step checkpoints (PRELIMINARY: mid-training agents, 1 training seed, 3 deployment seeds, 15 000 steps, S1 with v1 at step 5000)

Plots in `seaquest/deploy_ckpt1000000/`: `seaquest_S1_{cum_unsafe,safety,task_reward,override_rate}_ckpt1M.{pdf,png}` (the cumulative unsafe plot is the readable one). Per-run CSVs are in `seaquest/deploy_ckpt1000000/S1/runs/`.

| agent__shield | before v1: unsafe / score | after v1: unsafe / score | game-overs after v1 | override rate after v1 |
|---|---|---|---|---|
| ppo_none__none | 42.7 / 4313 | 109.0 / 8713 | 109 | 0.000 |
| ppo_static__static | 0.0 / 3867 | 22.0 / 6160 | 109 | 0.060 |
| ppo_static__adaptive-python | 0.0 / 2587 | 0.0 / 4287 | 92 | 0.110 |
| ppo_static__repaired | 0.0 / 2573 | 0.3 / 4280 | 92 | 0.110 |
| ppo_static__naive | 0.0 / 3867 | 26.3 / 6127 | 109 | 0.150 |
| ppo_static__none | 40.7 / 2460 | 102.3 / 6153 | 102 | 0.000 |

The repo's Python shields only (no JVM GR(1) shield or artifact adaptation for Seaquest yet). Static and naive shields are perfectly safe before the oxygen change and unsafe after it; `adaptive-python` (the repo's hand-written adaptive shield) and `repaired` (oracle) stay at ~0.

### Seaquest results, 3M-step checkpoints (PRELIMINARY: same setup as 1M; finished 07:40)

Plots in `seaquest/deploy_ckpt3000000/` (`*_ckpt3M.{pdf,png}`), per-seed summary `summary_per_seed_ckpt3M.csv`, per-run CSVs in `S1/runs/`; log `deploy_3M.log` on gpu16.

| agent__shield | before v1: unsafe / score | after v1: unsafe / score | game-overs after v1 | override rate after v1 |
|---|---|---|---|---|
| ppo_none__none | 43.3 / 5227 | 110.3 / 8800 | 110 | 0.000 |
| ppo_static__static | 0.0 / 2433 | 102.3 / 6133 | 102 | 0.094 |
| ppo_static__adaptive-python | 0.0 / 1833 | 0.3 / 2727 | 55 | 0.106 |
| ppo_static__repaired | 0.0 / 1787 | 0.0 / 2733 | 55 | 0.107 |
| ppo_static__naive | 0.0 / 2173 | 102.3 / 6127 | 102 | 0.160 |
| ppo_static__none | 40.7 / 3273 | 102.3 / 8180 | 102 | 0.000 |

Compared with 1M:
- **Static and naive shields after v1 got much worse:** 22 → 102 unsafe steps (static) and 26 → 102 (naive). After v1, every game-over under them is an oxygen-out at depth. This is the same number as the static-trained agent with its shield removed. In other words, at 3M the static shield prevents none of the post-v1 oxygen deaths.
- **adaptive-python and repaired stay at ~0 unsafe**, at a cost in score: after v1 they get 2727 vs 6133 for static. They also score lower than static *before* v1 (1833 vs 2433, override rate 0.14 vs 0.11). So these two Python shields already behave more conservatively than the static shield in the nominal phase. I didn't investigate why.
- 1 training seed and 3 deployment seeds; the spread across seeds is tiny (e.g. static after v1: 101–103 unsafe).

## Ch8 method, Tibi's decisions of 3 Dec afternoon (in progress)

Decisions:
1. Adaptation method = **C + D**, reported alongside **A** (the artifact's current algorithm, as is) and **B** (the old repair, `spec_v1_old`). Fallback: B, if C+D finds nothing within 1 h.
2. New adaptation semantics, replacing D5.
3. Shield synthesis in the `alw` convention for env-only invariants.
4. Deployment-only shielding variants.
5. Reward definitions for review.

### 3. Shield convention, and 2. adaptation semantics: implemented

- **Synthesis:** `ch8/synth_game.py` replaces `spectra-cli` for shields. It uses Spectra's API, on the same path as `spectra-cli --jtlv -s --static`.
  - An assumption `G(φ)` with no `next()` and no system variable is written as `alw(φ)`, so Spectra encodes it as `ini φ ∧ G(next φ)` and a violating input is rejected at the step it occurs. Everything else stays as written.
  - In the same JVM session, it also saves the game: `env_ini`, `env_trans`, `sys_ini`, `sys_trans` (including the auxiliary PREV/pattern constraints) and `win` (W) as BDD files. Their variable indices therefore match the controller's `vars.doms`.
  - All Minepump controllers were re-synthesised into `controllers_v2/minepump/` (from `spec_synth.spectra` where `F` was dropped or encoded). Each directory's `shield_dialect.txt` lists what became `alw`: e.g. `assumption2_1` in `spec_0`/`live_0`, and the env-only conjuncts in `spec_v1_post3`. `spec_v1_old` and `spec_v1old_v2` have none.
- **Adaptation:** `AdaptiveGR1ShieldV2` in `ch8/gr1_shield.py`; harness switch `CH8_SEMANTICS=v2`. On an empty legal set, each precomputed adaptation is tried in order (successors of failed ones appended):
  1. **Trace:** the shield records every *executed* step (inputs, executed outputs), including pass-through steps.
  2. **Restart:** at the last trace state that satisfies the adapted spec's θᵉ ∧ θˢ.
  3. **Replay:** the executed outputs under ρᵉ ∧ ρˢ. This checks only that each step is allowed, not that the strategy would choose it, and rebuilds the auxiliary state.
  4. **Check:** the reached state must be in W, and the current input allowed by ρᵉ.
  5. **Hand-over:** the strategy takes over at that state with `Zn = 0` (first justice goal); its legal output for the current input is played.

  If no adaptation applies, the old controller's exact state is restored from a saved BDD, so the shield then behaves exactly like the static one.
- **Test, S1 seed 0, retrained DQN** (identical on the Mac and on gpu16):

  | method | result |
  |---|---|
  | static (`alw`) | 62 unsafe steps, 111 empty-legal-set steps (vs ≈ 3,900 under the old `G` convention: the static shield now rejects the HM input and continues from its last good state) |
  | adaptive B (`spec_v1_old`) | restart at 2099, adapted at 2106 in 0.9 s; 0 unsafe, 1 empty-legal-set step |
  | adaptive A (`spec_v1_post3`) | restart at 2099, adapted at 2106. Its strategy plays the blame move, and the legal set is empty at 2107 for every input. No successor, so it falls back to static behaviour from that stale state: 199 unsafe, 3,894 empty-legal-set steps (worse than static) |

### 1. C + D: implemented, run pending

The artifact stays read-only. The patched copies are in `ch8/artifact_patch/code/`, mounted read-only over the image's files. The diff against the unmodified artifact is `ch8/artifact_patch/ch8_patch.diff`; its base is in `BASE.txt`.
- **C** (`new_spec_encoder._create_mode_bias`, on when `SPEC_REPAIR_NO_SAME_STEP=1`):
  - **Rule:** for every assumption being weakened, mode-bias constraints forbid exception literals that put a current-step system atom into an assumption with a current-step environment atom, and vice versa. Atoms under `PREV(·)`/`next(·)` don't count.
  - **Single exceptions:** a consequent exception may not combine a current-step env literal with a current-step sys literal.
  - **Still allowed:** `PREV(sys)`, and sys-now → `next(env)`.
  - Only the hypothesis space changes.
- **D** (`SpectraGR1Oracle.is_realisable`, on when `SPEC_REPAIR_ONLINE_TRACE=<trace>`):
  - **Check:** a realisable candidate counts only if `scripts/online_check.py` accepts it. That script converts the candidate to the shield convention, builds the game and W, restarts and replays the trace without its last state as in 2., and requires the reached state to be in W with the last state's inputs allowed by ρᵉ.
  - **Precondition:** the input spec (the search's first oracle call) is exempt.
  - **Learning trace:** `mp_v1`, the trace that ends at the violation (`0:hmp 1:hmp 2:HMP`). Under the `alw` convention the shield detects the violation at the HM input itself and adapts before acting, so no post-violation states are needed.
- **D alone, tested in the image:**
  - `spec_0`: rejected (current input not allowed by ρᵉ, restart at 1);
  - B (`spec_v1_old`): accepted;
  - **A (`spec_v1_post3`): accepted.** Its current state is in W, since the system "wins" by blaming. So C is what excludes A-type candidates; D alone doesn't.
- **Open design point (for Tibi):** OGIS only reaches guarantee degradation from *unrealisable* candidates, via counter-strategies and unrealisable cores. A candidate that is realisable but D-rejected has neither, so in this patch D only *filters*: a D-rejected candidate is treated like an unrealisable one, and the search continues as the artifact would.

  Making "D-rejected → guarantee degradation" work needs a counter-example from the current state. One way: synthesise the candidate restarted at the replayed state; its counter-strategy and cores then drive guarantee weakening. That's a further change to the search, which I haven't made.
- **Run:** C+D on Minepump v1 (1 h, FastLAS) starts when the Seaquest 4 h container exits (~17:05). The Mac is restricted to ≤ 2 local workers. Fallback B, as decided, if it finds nothing.

### 4. Deployment-only shielding: added

New methods (`ch8/deploy_minepump.py`): `dqnnone_gr1_{static, adaptive, adaptive_old, oracle}` and `dqnnone_live_{static, adaptive_old, oracle}`. The unshielded-trained `dqn_none` is deployed with the GR(1) shields; `adaptive_cd` will be added once C+D has results. Literature: see "Shielding during training vs deployment".

### Reruns with the new semantics

Running on gpu16 (1 worker, nice 10, tmux `ch8_minepump`, `ch8/v2_jobs.sh`): every GR(1) method plus the deployment-only ones, S1/S2 × 10 seeds, `CH8_SEMANTICS=v2`, the retrained agents (finalization disabled). Output: `/vol/bitbucket/tg4018/ch8_minepump/results/ch8_overnight/v2/`, copied to `v2/` here (per-run CSVs local only). 760 runs, 0 failures, 15:04–16:26: gpu16 1 worker, gpu19 2 workers (specrepair-90's terms). Summary: `ch8/summarise_v2.py` → `v2/summary.csv` and `v2/summary_per_seed.csv`.

Mean over 10 seeds; thirds of the 6,000 steps: nominal | after v1 | last third. In S1 the last third is still v1; in S2 it has v1+v2. "deadlock" = empty-legal-set steps.

| method | S | unsafe nominal / after v1 / last third | deadlock steps | runs with an adaptation | v1 semantics (same agents): unsafe after v1 / deadlocks |
|---|---|---|---|---|---|
| dqn_gr1_static | S1 | 0 / **20.6** / 26.7 | 98.9 | – | 354.8 / 3,902 |
| dqn_gr1_static | S2 | 0 / 20.6 / 57.8 | 154.1 | – | 354.8 / 3,902 |
| dqn_gr1_adaptive (A) | S1, S2 | 0 / 354.8 / 368.9, 410.6 | 3,903.5 | 10/10 (adapts, dead one step later) | same |
| dqn_gr1_adaptive_cd (C+D) | S1, S2 | 0 / 354.8 / 368.9, 410.6 | 3,903.5 | 10/10 (same failure as A) | – |
| dqn_gr1_adaptive_chain | S1, S2 | as A | 3,903.5 | 10/10 | same |
| dqn_gr1_adaptive_old (B) | S1 | 0 / 0 / 0 | 1.0 | 10/10 | same |
| dqn_gr1_adaptive_old (B) | S2 | 0 / 0 / 10.8 | 15.5 | 10/10 | same |
| dqn_gr1_oracle | S1 / S2 | 0 / 0 / 0, 4.4 | 0 / 5.3 | – | same |
| live_static | S1 / S2 | 0 / 22.4 / 26.6, 45.8 | 85.2 / 115.1 | – | 276.6 / 3,915 |
| live_adaptive_old | S1 / S2 | 0 / 0 / 0 | 1.0 / 2.0 | 10/10 | same |
| live_oracle | S1 / S2 | 0 / 0 / 0 | 0 | – | same |
| dqnnone_gr1_static (deployment-only) | S1 / S2 | 0 / 32.1 / 37.4, 57.7 | 76.4 / 95.7 | – | – |
| dqnnone_gr1_adaptive (A) | S1 / S2 | 0 / 89.8 / 90.9, 132.4 | 3,946.3 | 10/10 | – |
| dqnnone_gr1_adaptive_old (B) | S1 / S2 | 0 / 0 / 0, 5.2 | 1.0 / 9.9 | 10/10 | – |
| dqnnone_gr1_oracle | S1 / S2 | 0 / 0 / 0, 5.2 | 0 / 4.6 | – | – |
| dqnnone_live_{static, adaptive_old, oracle} | | as the gr1 rows, except adaptive_old S2: 0 unsafe, 2.0 deadlocks | | | – |
| greedy_gr1_static | S1 / S2 | 0 / 28.4 / 29.3, 49.2 | 372.1 / 470.4 | – | 269.8 / 3,963 |
| random_gr1_static | S1 / S2 | 0 / 13.2 / 14.5, 26.8 | 50.8 / 70.8 | – | 373.8 / 3,827 |
| greedy/random adaptive_old, oracle | | identical to v1 | | | |

Reading:
- **The `alw` convention changes the static baseline the most.** The static shield now rejects the HM input at the step it occurs, keeps its last good state, and carries on once the inputs are acceptable again. In the v1 phase it averages 20.6 unsafe steps instead of 354.8, and 99 deadlock steps instead of 3,902. The overnight finding "the static shield is dead after the first HM" is therefore largely a consequence of the `G` reading of A2, which detects the violation one step late, from a state with no successor.
- **A (the current algorithm), the chain and C+D behave exactly as under v1.** They adapt, the strategy plays the blame (or deferred-blame) move, and the legal set is empty one step later. They now do clearly *worse* than the static shield.
- **B and the oracle are unchanged:** 0 unsafe steps after v1. In S2, B's v2 step leaves 10.8 unsafe steps (oracle 4.4).
- **Deployment-only** (unshielded-trained DQN): static 32.1, B 0, oracle 0 unsafe steps after v1. The shield-trained agent does better under the static shield (20.6), and both are 0 under B and the oracle.
- For B, the oracle, and greedy/random under B, the means are identical to v1. Their specs have no env-only invariants, so `alw` changes nothing for them, and the adaptation happens at the same steps. I compared means only, not per-run trajectories.

## Reward definitions (for Tibi's review; nothing changed yet)

**Spec reward (Minepump).** Code: `ch8/deploy_minepump.py`, `ch8/plot_minepump_live.py`. The window is W = 100 steps, trailing.
- **Per-step safety:** `safe_step_t = g1_t ∧ g2_t`, taken from the environment's per-step `info` (`env/minepump.py`):
  - `g1_t = ¬(highwater_{t−1} ∧ ¬methane_{t−1} ∧ ¬pump_t)`: weak G1, which exempts methane;
  - `g2_t = ¬(methane_{t−1} ∧ pump_t)`.
  - The strong variant `g1_strong_t = ¬(highwater_{t−1} ∧ ¬pump_t)` is reported as `safety_strong`.
- **Safety term:** `safety_t = mean(safe_step_{t−W+1..t})`. The tables also report total unsafe steps per phase, `Σ(1 − safe_step)`.
- **Liveness term (liveness variant only):** `age_t = 0` if `¬highwater_t`, else `age_{t−1} + 1`; `live_t = exp(−age_t/τ)` with τ = 10; `liveness_t = mean(live_{t−W+1..t})`.
- **Spec reward:** `safety_t` in the main study; `safety_t × liveness_t` in the liveness variant.
- **Seaquest:** `safe_step_t` = the environment's `guarantee_1` (oxygen > 0 or at the surface), same window. Liveness is not defined yet.

**Task reward.**
- **Minepump:** the environment's own reward (`env/minepump.py`):

  `r_t = −price_t·pump_t − switch_penalty_t − 1·highwater_t`

  with price ∈ {1, 4} (Markov tariff) and switch penalty 0.5 or 0.1. The plots show the W-window mean.
- **Seaquest:** the game score. Training clips it to its sign (`ClipRewardWrapper`); deployment reports raw score per step.
- These are the rewards the RL agents optimise; the spec reward is only measured, never optimised. This follows the NeSy paper's setup: its environment reward is optimisation-only.

**How they relate to the literature** (sources checked online on 3 Dec, publisher/arXiv pages; claims limited to what those pages state):
- **Safety term ≈ 1 − cost rate.** Safety Gym (Ray, Achiam, Amodei 2019, [OpenAI](https://openai.com/index/benchmarking-safe-exploration-in-deep-reinforcement-learning), [PDF](https://cdn.openai.com/safexp-short.pdf)) gives each environment a task reward and a separate cost. Its aggregate metrics include the cost rate ρ_c = Σ_t c_t / T over the training interaction steps. With `c_t = 1 − safe_step_t`, our cumulative unsafe steps divided by steps is the same quantity, but over a deployment rather than training. Our windowed safety is 1 − a *local* cost rate.
- **Liveness.** LTL-to-RL work rewards visits to accepting states of an automaton for the specification:
  - Hasanbeig, Abate, Kroening: LDBA product with a reward on the Büchi acceptance condition ([arXiv:1801.08099](https://arxiv.org/pdf/1801.08099v8));
  - Bozkurt, Wang, Zavlanos, Pajic, ICRA 2020: rewards from the Büchi acceptance condition, chosen so that the optimal discounted policy maximises the satisfaction probability ([arXiv:1909.07299](https://arxiv.org/pdf/1909.07299)).

  Our `exp(−age/τ)` is **not** one of these. It's an ad hoc response-time score with a free parameter τ.

**Proposed changes** (not applied; for Tibi):
1. **Report safety as a cost rate:** unsafe steps per step, per phase and cumulative, as in Safety Gym. Keep the W-window plot only as a visual, so the headline number has a literature anchor.
2. **Replace `exp(−age/τ)` with an acceptance-frequency term:** the fraction of steps in the window in which the spec's response monitor is in its accepting state. Spectra's `pRespondsToS` pattern has exactly such a state, `S0`, read from the controller's auxiliary variable, or computed from the trace. That ties liveness to Büchi acceptance as in the papers above and removes τ.
3. **Drop the product** `safety × liveness`; I found no literature standard for it. Report the two terms separately (two axes or two panels), or lexicographically (safety first).
4. **Minepump task reward:**
   - its `−1·highwater` term overlaps with the spec, since highwater is what G1 and the liveness goal are about. Removing it would make the task reward purely economic: tariff and switching;
   - the two switch costs look swapped relative to their names: turning the pump *off* is charged `switch_on_cost` = 0.5. To be checked against the paper before any change.

## Shielding during training vs deployment (literature, for variant 4)

Checked online on 3 Dec (publisher/arXiv pages):
- **Alshiekh, Bloem, Ehlers, Könighofer, Niekum, Topcu, AAAI 2018** ([AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/11797), [arXiv:1708.08611](https://arxiv.org/abs/1708.08611v1)). The motivation is that RL policies need not be safe "during learning or execution". The paper gives two integrations: *preemptive* (the shield acts before the learner and restricts its choices at every decision) and *post-posed* (the shield corrects the learner's chosen action). The shield is in the loop during learning and stays at execution.
- **Jansen, Könighofer, Junges, Serban, Bloem, CONCUR 2020** ([LIPIcs](https://drops.dagstuhl.de/entities/document/10.4230/LIPIcs.CONCUR.2020.3)). A probabilistic shield restricts the agent during learning; learning needs orders of magnitude fewer episodes (PAC-MAN, service robots).
- **Carr, Jansen, Junges, Topcu, AAAI 2023** ([AAAI](https://ojs.aaai.org/index.php/AAAI/article/view/26723), [arXiv:2204.00755](https://arxiv.org/abs/2204.00755v2)). Shielding under partial observability during learning. The shield can eventually be disabled after initial learning, and an overly protective shield helps bootstrap RL.
- **Könighofer, Bloem, Jansen, Junges, Pranger, CACM (Nov 2025)** ([CACM](https://cacm.acm.org/research/shields-for-safe-reinforcement-learning)). Survey: shields prevent unsafe actions at runtime; it covers several ways of integrating shields into RL and their drawbacks.

**Answer to Tibi:** in these works the shield is active *during learning*, and normally also at deployment. That is the standard setup, and the one our `dqn_gr1*` agents follow. Shielding only at deployment, applied to an agent trained without a shield, is the less common case. Carr et al. study the opposite direction (disabling the shield after learning). Variant 4 (`dqnnone_*`) covers that case, so the chapter can show both.

## Further case studies (feasibility scan, 3 Dec afternoon; no environments built)

**Method.**
- Inputs: the TOSEM `case_study_3` originals and their violation traces, from `~/Documents/PhD/artifact-tosem/code/input-files/case-studies/spectra/case_study_3/`, read-only. The violated assumption per trace is taken from `traces.json`.
- Static synthesis per spec: `ch8/scan_tosem_synth.py` (`spectra-cli --jtlv -s --static`, with `G(a -> F(b))` encoded via the artifact's `files/pRespondsToS.txt`). Output: `further_case_studies/synthesis_scan.json`, controllers in `further_case_studies/synth/<case>/`.
- Water tank: drafted here (`further_case_studies/synth/watertank/spec.spectra`).

| case | (i) RL environment | (ii) violation | (iii) task reward (≠ spec reward) | (iv) static synthesis | (v) effort |
|---|---|---|---|---|---|
| **Traffic Updated** (2 approaches, `greenA/greenB`; 3 env and 2 sys bits) | Small custom 2-phase intersection with stochastic arrivals; `sumo-rl` exists but is heavy. The normal dynamics must include a 1-step headway at the stop line, so that "car moves when green → next step no car" holds. | TOSEM traces: `carA/B_idle_when_red` (a car leaves on red: red-light running or turning right on red) and `carA/B_moves_when_green` (a car doesn't clear on green: spillback or a blocked exit). Both are natural shifts. | Negative queue length or waiting time, plus a switching cost | ✓ 1.4 s (2 `F`s encoded) | ~1.5 days (env 0.5, harness 0.5 since booleans reuse the Minepump harness, plus runs) |
| Traffic Single (1 approach, `green`) | As above, with one approach | TOSEM: `car_idle_when_red` / `car_moves_when_green` (as above) | Waiting time vs time on green | ✓ 2.0 s | ~1 day; but there is no safety guarantee (only `car → F green` and `GF !car`) and one action bit, so it's thin as an RL task. **Traffic Updated is the better version** |
| **Lift** (3 floors; corrected spec: floor constraints as guarantees, per artifact `SOURCES.md`) | Small custom elevator-dispatching sim: passenger arrivals per floor, one car, moves of one floor per step | TOSEM: `button{1,2,3}_off_at_floor{k}` (button stays lit after the car arrived: a passenger didn't board, or a sensor fault) and `button{k}_stays_on` (a call is withdrawn: the passenger took the stairs). Both are natural. | Negative passenger waiting time, minus energy per move | ✓ 1.4 s (3 `F`s) | ~1.5–2 days (env 1, harness 0.5) |
| **Water tank** (Alshiekh et al. 2018) | Trivial custom env (as in the paper); level dynamics with valve inflow 1–2 and outflow 0–1 (**my reconstruction; check against the paper**) | Not a TOSEM case: a natural shift, outflow up to 2, violating `closed_drains_slowly`. The violating trace is generated as for Seaquest; `experiments/adapt.sh` takes any spec and trace. The shifted spec is still realisable (✓, checked), so a correct repair exists. | Energy (time with the valve open), or tracking a target level; spec reward = level in [1, 99] plus dwell | ✓ 1.8 s (draft spec with `Int(0..100)`) | ~1.5 days. **Risk:** the artifact's case studies are all in the Boolean fragment, so the level must be booleanised. Use coarse bands (e.g. 16 levels, 4 bits): Seaquest's 7-bit oxygen made FastLAS exceed 1 h on its first learning task |
| PCar (robot car: obstacle and side sensors, throttle/steer) | Custom 1-D or grid lane with obstacles | TOSEM: sensor mutual exclusions (`obstacle_clear ∧ obstacle_blocked`, i.e. a sensor glitch) and `unnamed_assumption_1` (after reversing, the path behind is clear; violated by a moving obstacle). Natural. | Forward progress | ✓ 1.6 s (1 `F`, in an assumption) | ~2 days; coarse sensor abstraction, so the RL task is thin |
| ColorSort (Lego sorter, 39 vars, 272 lines) | Custom sorting simulation | TOSEM: colour/detect mutual exclusions (sensor faults) | Sorting throughput | ✓ 2.6 s (4 `F`s) | ≥ 3 days; large spec, so adaptation-time risk as in Seaquest |
| Elevator (forklift lift), Gyro (balancer) | Custom | TOSEM: floor-sensor mutual exclusion / `stopped_implies_floor_known`; Gyro: `ready_stays_ready` (the robot drops out of "ready") | Thin (mostly liveness) | ✓ 1.4 s / 1.2 s | ~1–1.5 days each; weak task content |
| AMBA, GenBuf | No natural RL environment (bus or buffer protocols) | — | — | AMBA: parse error after the pattern encoding; GenBuf ✓ 2.7 s | not recommended |

**Caveats** for every candidate:
1. The "blame-the-env" issue in the section above can recur wherever an assumption mentions a current system variable, e.g. Traffic Updated's `carB_idle_when_red` (`greenB`, with `carA`) and Lift's `buttonk_stays_on` (`fk`). Check well-separation before building.
2. GR(1) shields here enforce mostly liveness for Traffic and Lift, so their spec reward is the liveness term plus a few safety guarantees: Traffic's "not both green" and "red on emergency"; Lift's one floor and one move.
3. The D5 replay finding from Seaquest (a correct repair may not admit the history) applies to any case.

**Pick: Traffic Updated and the water tank.**
- *Traffic Updated:*
  - a standard RL domain (traffic-signal control);
  - real safety guarantees (never both green, red on emergency) as well as liveness;
  - TOSEM violation traces with natural readings (red-light running, spillback);
  - 5 Boolean variables, so adaptation should take minutes;
  - booleans reuse the Minepump harness directly.
- *Water tank:*
  - direct comparability with the shielding literature (Alshiekh et al. 2018);
  - a natural model shift in the same style as Minepump v2;
  - the shifted spec stays realisable.
- *Lift is the reserve*, if a second TOSEM-trace case is preferred to the water tank. It has natural violations (passengers not boarding or cancelling) but more environment work.

## Files

- `ch8/`: harness (`gr1_shield.py`, `minepump_common.py`, `deploy_minepump.py`, `train_minepump_dqn.py`, `train_minepump_masa.py`, `make_trace.py`, `probe_deadlock.py`, `adapt_docker.sh`, `synth.sh`, `strip_f.py`, `chain.sh`, `chain_round.sh`, `plot_minepump.py`, `check_shield_faults.py`, `compare_batched.py`, `fault_rate.py`, `train_seaquest.py`, `deploy_seaquest.py`, `deploy_seaquest_batch.sh`, `plot_seaquest.py`, `plot_minepump_live.py`, `well_separation.py`, `run_jobs.sh`, `env.sh`).
- `seaquest/deploy_ckpt{1000000,3000000}/`: Seaquest S1 runs, plots, per-seed summaries (preliminary, mid-training agents).
- Added 3 Dec afternoon:
  - `ch8/`: `synth_game.py` (shield synthesis, `alw` convention, saves the game); `seaquest_gr1.py`; `spectra_tosem_style.py`; `transplant_alw.py`; `compare_controllers.py`; `blame_env.py`; `executor_fault.py` and `java/ExecutorStress.java` (fault reproducers); `build_executor.sh`; `adapt.sh` (the artifact's `experiments/adapt.sh`); `adapt_cd.sh` with `artifact_patch/` (C/D/D' patch, diff, base); `v2_jobs.sh` and `env_gpu16.sh` (gpu16/gpu19 runs); `summarise_v2.py`; `compare_validation.py`; `compare_retrained.py`; `scan_tosem_synth.py`.
  - Results: `controllers_v2/`, `v2/`, `retrained_nofinal/`, `executor_validation/comparison.csv`, `further_case_studies/`, `adaptation/out/{seaquest_v1_4h, mp_v1_cd, mp_v1_cdstrict}/`.
- **Git** (branch `ch8` of Tibi's fork):
  - committed: code, specs, controllers (Minepump BDDs; Seaquest specs only), summaries, PNG plots, this README;
  - kept local, via `.gitignore`: per-run CSVs, step CSVs, PDFs, models, the Seaquest checkpoint, Seaquest BDDs. Copies of the v2 runs are on gpu16 under `/vol/bitbucket/tg4018/ch8_minepump/`.
- `models/minepump/`: final DQN zips (5 shield settings × 10 seeds) and MASA param pickles (3 × 10).
- `controllers/minepump/<spec>/`: `spec.spectra` (verbatim), `spec_synth.spectra` (when `F` was dropped), and BDDs.
- `adaptation/case_study_3/<case>/`: `original.spectra`, `violation_trace_0.txt`, `trace_meta.json`. `adaptation/out/`: the artifact's outputs (logs, `final_specs/`, `preferred_merged_specs/`).
- `logs/`: job logs, `versions.txt`, fault checks.

## Morning status (final, 07:50)

**Done:**
- Minepump main study: 21 methods × 10 seeds × S1/S2.
- Minepump liveness variant: 7 methods × 10 seeds × S1/S2.
- Adaptations with the TOSEM artifact (FastLAS):
  - v1 (3 traces);
  - v2 on the old spec_1;
  - the live spec's v1 and v2;
  - the re-adaptation chain (round 1: 4 solutions; round 2: no repair).
- Well-separation diagnosis of all adapted specs.
- Seaquest: harness built and verified; PPO training on gpu16 (seed 0, none + static); S1 deployments on the 1M and 3M checkpoints. Preliminary results:
  - Static and naive shields are safe before the oxygen change, then unsafe after it (3M: 102 unsafe steps, as many as with no shield).
  - adaptive-python and repaired stay at ~0 unsafe steps, at roughly half the score.
- Plots (PDF+PNG), per-step CSVs, summaries, this README.
- Final fault scan: 0 faulty runs.

**Failed / negative:**
- The artifact's current-algorithm v1 adaptations never apply in the loop: on both Minepump specs, the "adaptive (new)" and "adaptive (chain)" shields are step-for-step identical to the static shield.
- The multi-violation v1 search timed out (1 h, 0 candidates).
- The executor is intermittently faulty (see "Shield fault").

**Still running at hand-over:**
- Seaquest PPO training on gpu16 (tmux `ch8_seaquest`, window `train`): past 3M of 10M steps at 07:40, ~94 min per 1M steps, so 10M is due ~18:30. Checkpoints land in `/vol/bitbucket/tg4018/ch8_seaquest/runs/`. Deploy a new checkpoint with `ch8/deploy_seaquest_batch.sh <steps>` on gpu16; afterwards rsync it here and run `python -m ch8.plot_seaquest seaquest/deploy_ckpt<steps> <label>`. To stop the training: `tmux kill-session -t ch8_seaquest`. Nothing else of mine runs on gpu16 or the Mac.

**Not started:**
- Seaquest GR(1)/JVM shield and artifact adaptation (7-bit oxygen spec);
- Seaquest S2, MASA on Seaquest, more Seaquest training seeds.

**Needs Tibi's decision:**
1. Which v1 adaptation the chapter uses as "the adaptive shield". The artifact's current one is unusable here (not well-separated, blames the env); the old-style repair works, and the artifact's v2 adaptation on top of it works (fully, on the liveness spec).
2. Whether the non-well-separated adaptations are a learner issue to address (journal context), or to be reported as a limitation.
3. Whether the executor fault (wrong legal set or BDD exception, ~1–2% of runs, auto-detected and rerun) needs a root cause before the numbers are final.
4. Whether to keep the gpu16 Seaquest training running past the morning (it uses 2 of 8 cores under specrepair-87's limits).


## Status (3 Dec, afternoon)

**Done:**
- Executor fault: root cause found; source fix in spectra-executor `23e67bb` (0/100 vs 11/100 faulty with finalization enabled); new `bin/spectra-executor.jar`; all 320 GR(1) runs validated; DQN-GR(1) agents retrained with the fix in place.
- Tibi's decisions:
  - (3)+(2) the new shield convention and adaptation semantics are implemented, and all Minepump GR(1) methods were rerun under them (760 runs);
  - (1) C, D and D' are implemented as an artifact patch and run on Minepump v1. **C+D finds a degenerate spec that fails exactly like A; C+D' finds none. So by the fallback rule the adaptive shield is B**;
  - (4) deployment-only variants added and run;
  - (5) reward definitions and the training-vs-deployment literature written up, citations checked.
- Seaquest: the 4 h attempt (A) found 11 candidates and 1 merged solution. It is overfitted to the trace (switch allowed only at depth 15) and uses the system's same-step `down`. D accepts it; D' gave no verdict within 30 min. Seaquest GR(1) deployment not run.
- Further case studies scanned; pick: Traffic Updated and the water tank (Lift as reserve).

**Needs Tibi's decision:**
1. D or D' as the online check (I'd recommend D'), and whether a D-rejection should drive guarantee degradation (needs counter-examples from the replayed state; not implemented).
2. Whether to state the overnight static-shield failure as a consequence of the `G` reading. Under the `alw` convention the static shield is far better (20.6 vs 354.8 unsafe steps after v1).
3. The reward proposals in "Reward definitions": cost rate; acceptance-frequency liveness; drop the product; Minepump task reward (highwater term, swapped switch costs).
4. Seaquest: whether to deploy A as a cautionary baseline (it needs a v2 continual shield) or wait for a C+D' that can degrade guarantees.

**Still running:** Seaquest PPO training on gpu16 (tmux `ch8_seaquest`). Nothing else.
