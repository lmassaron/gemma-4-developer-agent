# Field Manual: Competing in Stochastic LLM Agent Benchmarks & Tuning Agent Harnesses

> **Purpose**: A practical, self-contained learning guide distilling the statistical, systems-engineering, prompt-architecture, and fine-tuning lessons from **38 Kaggle submissions**, **48+ local SWE-bench tasks**, and post-competition community analyses in the **Google Gemma 4 Developer Agent Competition** (`2026`).

---

## 1. Mindset Shift: Why Agent Competitions Break Classic Kaggle Intuition

In classic tabular, computer vision, or static NLP competitions, you submit **deterministic predictions** (or a deterministic forward pass) evaluated over tens of thousands of rows. A `+0.005` gain on a well-split local CV and Public LB is usually real, additive, and reproducible.

In a **coding or tool-use agent competition**, you are **not** submitting predictions. You are submitting a **closed-loop control policy** (`system.md` + `eval_config.yaml` + `sampling.yaml` + tool schemas + optional adapter) that will execute **10 to 40 sequential decisions** inside an unseen, stateful Linux container. Three physical realities change everything:

### A. Cascading Trajectory Variance ("Butterfly Effect" at `T = 0.2`)
Even at low sampling temperature (`temperature: 0.2`), a 1-token difference in Turn 2 (`git grep foo` vs. `git grep bar`) changes the tool output in Turn 3, which shifts context length in Turn 8, which changes whether history compaction fires in Turn 12, flipping a `1` (resolved) to a `0` (failed).
- Across repeated runs of the **exact same `.zip`** on `N = 58` tasks, independent post-mortems measured single-run standard deviation at **$\sigma \approx 1.5$ tasks (`~0.026` LB)**:
  - Submitting the **identical file** produced `0.15, 0.18, 0.15, 0.17, 0.15, 0.18, 0.17` across 7 runs (Brejesh Balakrishnan), `0.20, 0.17, 0.12` across 3 runs (Dheeraj Piduru, same `flexonafft_v2` lean-6 config as our `v53`), `0.22` vs. `0.17` Public / `0.18` Private (`score_022_submission`), and `0.18` vs. `0.15` Public / `0.12–0.13` Private (`v45` vs. `v52a`).
- **Statistical Power Reality**: Detecting a genuine `+1`-task (`+0.017` LB) improvement between two agents at `80%` statistical power requires **18 to 37 runs per candidate**! A single Public LB submission **cannot** see a 1-to-2 task improvement — it only detects catastrophic breakages (`-4` tasks or timeouts).

### B. The "Frozen Single-Run Split" Winner's Curse
When an evaluation platform runs your agent **once** over ~118 hidden tasks and splits that single execution into `58` Public tasks and `60` Private tasks:
- Every submission score is $S_{\text{pub}} = \mu + \epsilon_{\text{pub}}$ and $S_{\text{priv}} = \mu + \epsilon_{\text{priv}}$, where $\epsilon_{\text{pub}}$ and $\epsilon_{\text{priv}}$ are **independent** zero-mean draws from separate task subsets.
- If 5,000+ teams make 48,000+ submissions of `~0.18`-true-mean agents, dozens of runs will hit a $+3\sigma$ Public draw (`14/58 = 0.24`) — and almost all of them will regress to `0.17–0.20` on Private LB (which is why `#2` place overall on Private LB was `0.22` and `#5–#20` were `0.20`, despite 20+ teams sitting at `0.24` on Public LB!).
- Within your own team, picking the submission row with the highest Public score (`v45 = 0.18`) out of 10+ similar tries selects maximal $\epsilon_{\text{pub}} > 0$, setting up sharp Private regression (`0.12`), whereas selecting by **pooled multi-run mean** (`score_022_submission`, mean `0.198` -> **`0.18` Private**) + **large-`N` local CV** (`v40`, `29/48` -> **`0.17` Private**) avoids the Winner's Curse completely.

### C. Cliff-Edge System Constraints
Unlike ML loss functions, agent harnesses have **hard step-function cliffs**:
- **Global wall-clock cliff (`12h` total)**: Raising `max_tool_calls` from `28 -> 40` doesn't hurt solvable tasks (which finish in `10–14` calls), **it lets the ~78% unsolvable tasks burn full 8-minute timeouts**, pushing average task duration past `12h / 118 ≈ 6.1 min` and destroying the entire submission (`ERR`).
- **Parser/validator cliffs**: One stray `{arguments}` brace in `system.md` (`v16 -> 0.00`), one unescaped `vision_tower` LoRA target (`v35 -> ERR`), or one `scale=2.0` SVD merge (`v21/v24 -> 0.00`) zeroes out everything.

---

## 2. Anatomy of an Agent Harness: The 5 Coupled Loops You Are Tuning

```mermaid
flowchart LR
    I["Issue + Repo"] --> C["1. Context & Compaction<br/>(~14.3k token cliff)"]
    C --> T["2. Reasoning vs Output<br/>(tb=4096 / out=8192)"]
    T --> A["3. Tool Action & Edit<br/>(6 tools / edit_file)"]
    A --> V["4. Bounded Verification<br/>(py_compile + 1 check)"]
    V --> B["5. Call & Time Reserve<br/>(28 calls / 8m / 12h cap)"]
    B -->|Next Turn| C
```

Tuning an agent harness is **systems control engineering**. Every parameter belongs to one of five coupled loops:

### Loop 1: Context Window & History Compaction (`The #1 Hidden Killer`)
Most agent frameworks (including Google ADK in this competition) summarize or truncate conversation history once accumulated prompt + thought + tool-response tokens cross a threshold (here **~`14,336` tokens**).
- **Empirical impact**: Roughly `80%` of SWE-bench trajectories hit compaction; controlling for task difficulty, **odds of solving drop by half (`OR = 0.50`) after the first compaction** and fall further (`OR = 0.39`) after two or more. Agents that have not made their first edit before compaction almost never recover.
- **Why "obvious" fixes backfire**:
  - *Repeating `{problem_description}` inside `prompts/system.md`* (`v47_safe28`, `v51`, and independent community tests) seems like a smart way to survive compaction — **but `system.md` is prepended to every turn**, charging an extra `1,000–3,000` tokens from Turn 1 onward and **triggering compaction 3–5 turns earlier** (`0.18 -> 0.13` LB)!
- **What actually works (Context Hygiene)**:
  - Keep `prompts/system.md` lean (`~4.5–5.5 KB`), concrete, and free of duplicated issue state.
  - Enforce **bounded reads** (`80–120` lines around target functions, never whole-file dumps).
  - Enforce **filtered searches**: `git grep -n -F 'symbol' -- '*.py' ':!tests/' | head -n 30` (leaving off `':!tests/'` in `v52b` flooded the 30-line cap with test matches on large repos and cost `-0.04` LB).

### Loop 2: Reasoning vs. Action Serialization (`thinking_budget` × `max_output_tokens`)
Reasoning-enabled models emit `<thought>...</thought>` tokens *before* emitting `<|tool_call>call:...{...}<tool_call|>` inside a single `max_output_tokens` envelope.
- **Starve `thinking_budget` (`1024–2560`)**: The model misdiagnoses multi-file bugs (`max 0.15` LB across 10 submissions vs. `0.17–0.18` at `4096`).
- **Disable thoughts altogether**: Increases malformed tool-call JSON and causes slower, looping bash exploration.
- **Choke `max_output_tokens` (`6144` with `thinking_budget: 4096`)**: Leaves only `2,048` tokens to serialize `edit_file` (`old_string` + `new_string`). Whenever a thought runs near `4,096` tokens on a 60-line function edit, the tool call truncates mid-string (`0` out of `5` runs with `max_output_tokens < 8192` ever exceeded `0.13` Public LB).
- **Rule of thumb**: Set `max_output_tokens >= 2 × thinking_budget` (`8192` with `4096`).

### Loop 3: Tool Surface & Edit Mechanics
Every extra tool registered in `agent.yaml` adds schema tokens to every turn and creates decision ambiguity.
- **Prune overlapping tools**: Stripping redundant repository-graph/listing tools down to the **6 orthogonal primitives** (`run_command`, `read_file`, `edit_file`, `write_file`, `get_status`, `submit_patch`) matched or beat 9-tool bundles with lower token overhead.
- **Respect model-specific tool failure modes**: In our forensic audit of `362` native Gemma 4 `edit_file` calls, **`28.5%` failed** (`55.3%` delimiter/backtick schema corruption, `39.8%` `old_string_not_found`).
- **Design recovery rules carefully — and watch for "Perverse Literalism"**:
  - *Good rule* (`exp021` / `v40`): Short unique `old_string`; inspect the returned span/diff after any failed **or flexible** match; after 2 failed matches, apply a verified Python replacement and run `py_compile`.
  - *Bad edit #1* (`v45`): Telling the model *"If `edit_file` returns `status: ok`, do not repeat it, regardless of strategy"* prevented fixing fuzzy/flexible matches that landed at the wrong indentation (`0.18` Public -> `0.12` Private).
  - *Bad edit #2* (`v51`): Telling the model *"Never use `write_file` on `/tmp` or scratch repro scripts"* caused Gemma to obey literally by writing `repro.py` **inside `/workspace` instead of `/tmp`** on 50% of tasks — polluting `git diff` and crashing the score to **`0.03` Public / `0.00` Private**! Always phrase prohibitions positively (*"Put any scratch probe in `/tmp/check.py` via `run_command` heredoc; keep `/workspace` clean"*).

### Loop 4: Verification & Stopping Rules
- **Why "Always run pytest until green" fails in sandboxes**: Competition sandboxes often disable `pytest`, omit optional C/network test dependencies, or require 120+ seconds for full test collection. When `v34` mandated explicit test-runner verification before submission, the agent undid valid fixes or burned all 28 calls fighting environment errors (`0.10` Public / `0.12` Private).
- **What works**:
  1. Combine syntax compilation + one bounded (`35s`), targeted Python assertion or single test node (`python -m py_compile changed.py && timeout -k 2s 35s python /tmp/check.py`).
  2. Never pipe test commands through `| tail -n 40` without `set -o pipefail` (pipes mask non-zero exit codes as `0`!).
  3. **Stop when supported**: Once compilation + focused behavioral check pass and `git diff` is clean, call `submit_patch` immediately rather than "polishing".

### Loop 5: Reverse-Engineering Harness Source Code Early
Before writing a single prompt rule, **read every line of the competition evaluation harness** (`verification.py`, `adk_runner.py`, `check_submission.py`):
- Reading the harness revealed that `eval_config.yaml`'s `timeout_seconds` sometimes controlled *both* per-command bash timeouts and evaluator `pytest` timeouts; that `get_status` and `submit_patch` were **free calls** (not counted against `max_tool_calls`); that untracked files in `/workspace` were staged into the graded patch; and that `{problem_description}` / `{hints?}` were the *only* legal `{}` templates in ADK `system.md`.

---

## 3. Fine-Tuning Open-Weights Agents (SFT / LoRA / DPO): What Works vs. What Hurts

A striking lesson across both our 38 submissions and community reports (`Japan Open Data Lab`'s 1,800 E4B trials, `Mobassir`, `ayush04barai`) is **why naive SFT hurts agents — and what narrow surgical recipe actually helps**:

| Approach | Examples | Observed Outcome | Root Cause |
|---|---|---|---|
| **Full-Trajectory Teacher SFT (all layers, thoughts + bash + edits)** | `v4`, `v21`, `v33`, `v46` (`410` modules) | **`-0.02` to `-0.05` LB** vs. base (`v46`: `0.15` Pub / `0.12` Priv) | Training on off-policy `<thought>` traces distorts native reasoning calibration, lengthens turns (`14.5` vs `12.5`), and adds 4.5× LoRA latency. |
| **Aggressive SVD Rank Compression / High LoRA Alpha (`scale=2.0`)** | `v21`, `v24`, `v28`–`v31` | `0.00` at `scale=2.0`; `0.10–0.15` at `scale=1.0` | Quantized `w4a16` weights are brittle to large adapter perturbations across early layers (`layers 0..29`). |
| **Surgical Upper-Layer Action-Span SFT / DPO (`loss=0` on thoughts & bash)** | `v48` (Edit SFT) & `v49` (Edit DPO), `layers 30..59` (`90` modules) | **`+1` task / `100%` clean `submit_patch` locally; `+0.02` on Private LB** (`0.15` vs `0.13` on `v47_safe28` base) | Preserves 100% of native Gemma 4 reasoning & exploration while cutting `edit_file` span NLL by `-33%` and widening valid-vs-corrupt edit margin by `+57%`. |

> **Golden Rule for Agent LoRA Experiments**: **Never confound a new LoRA adapter with a simultaneous wrapper/prompt change.** We attached `v48` and `v49` to the newly modified `v47_safe28` wrapper (`{problem_description}` pinned + `max_output_tokens: 6144`). When all three scored `0.13` on Public LB, we threw out the LoRAs — only to discover post-competition that on Private LB **both `v48_safe28` (`0.15`) and `v49_safe28` (`0.15`) beat `v47_safe28` (`0.13`) by `+0.02`**! Attached to unpinned `score_022_submission` (`0.18` Private), `v48`/`v49` was our strongest shot at `0.20` (Top-20).

---

## 4. Building a Trustworthy Local Validation Lab

To avoid flying blind on a noisy `58`-task Public LB, structure your local lab around four rules:

### Rule 1: Strict Inference & Harness Parity
Do **not** approximate quantized vLLM (`w4a16-ct` with `thinking_budget=4096`) using unquantized `bf16` HuggingFace `generate()` with `enable_thinking=False`. In our lab, `enable_thinking=False` accurately ranked prompts *within* a family (`v40 > v32 > v37 > v34 > v51`), **but systematically penalized Patchsmith prompts** (`v42 = 4/12` vs `v40 = 8/12`) because Patchsmith relies on `<thought>` blocks rather than explicit turn-number schedules. Run the **exact same vLLM engine, quantization, compaction limit, and grading script** locally as on the server.

### Rule 2: Paired Multi-Suite Evaluation (`N >= 48`) + Discordance Tracking
- Build at least **4 stratified 12-task suites (`N >= 48` total)** spanning distinct repositories and difficulty tiers (`core_12`, `heldout_12` unseen repos, `nearmiss_hard12` edit-heavy bugs, `sympy12` deep algorithmic bugs) — **and never let any candidate skip the matrix before Kaggle submission**.
- Compare Candidate $B$ against Baseline $A$ on **paired tasks** by counting task flips:
  - $n_{10}$ = tasks $A$ solved and $B$ failed; $n_{01}$ = tasks $B$ solved and $A$ failed.
  - Seed discordance $d = (n_{10} + n_{01}) / N$ directly estimates your leaderboard single-draw noise $\sigma \approx \sqrt{N_{\text{LB}} \cdot d / 2}$.
  - Require `K >= 2` seeds on promising candidates before concluding an edit helped.

### Rule 3: Track Mechanistic Leading Indicators, Not Just Pass/Fail
On a 48-task suite, binary pass rate is coarse (`1` task = `2.1%`), **but trajectory telemetry over `48 × 15 = 720` tool calls has high statistical power!** Log these six metrics automatically after every benchmark run:
1. **Compaction rate** (`%` of episodes hitting token compaction, and mean turn of first compaction).
2. **Edit error rate** (`%` of `edit_file` calls returning schema or `old_string_not_found` errors).
3. **Clean exit rate** (`%` of resolved tasks calling `submit_patch` cleanly vs. relying on timeout `ANYTIME` diff scraping).
4. **Workspace pollution rate** (`%` of diffs containing untracked scratch files like `repro.py` — would have caught `v51` instantly!).
5. **Empty patch rate** (`%` of episodes ending with a 0-byte diff).
6. **Projected 12h wall-clock budget**: $\text{Projected Hours} = \frac{N_{\text{total}} \times \overline{t}_{\text{all tasks}}}{\text{concurrency} \times 3600}$ (require `< 9.5h` out of `12h` margin).

### Rule 4: Strict One-Variable Ablation Ledger
Maintain a single append-only experiment ledger where **every candidate changes exactly one hypothesis** from a measured parent. Whenever two things change at once (e.g., `v47` changing `28 -> 40` calls + `{problem_description}` pinning; `v48_safe28` changing zero-shot -> LoRA + unpinned -> pinned + `8192 -> 6144`), attribution breaks down under time pressure.

---

## 5. Week-by-Week Playbook for Your Next Agent Competition

| Phase | Primary Goal | Concrete Actions | What **NOT** to Do |
|---|---|---|---|
| **Week 1: Harness & Noise Calibration** | Know the exact rules, runtime, and $\sigma_{\text{LB}}$ | 1. Decompile the official runner, compaction logic, timeouts, and scorer.<br>2. Stand up an **exact-parity local vLLM harness** + `48–60` stratified tasks across `>=8` unseen repos.<br>3. Submit **1 strong clean baseline twice unchanged** early to measure real $\sigma_{\text{LB}}$ and runtime headroom. | Don't write 10-KB complex multi-agent prompts before measuring baseline failure modes. |
| **Weeks 2–3: Mechanical Failure Elimination** | Fix harness bottlenecks (`compaction`, `timeouts`, `empty diffs`) | 1. Tune structural budgets (`max_time_minutes`, `max_tool_calls`, `thinking_budget`, `max_output_tokens`, `timeout_seconds`) to hit the Pareto ridge.<br>2. Prune noisy tools and enforce bounded reads/greps.<br>3. Gate every prompt edit on the full `48`-task local CV + clean telemetry checks. | Don't chase `+0.01` (`1`-task) Public LB wiggles; never ship a prompt rule tested on only 3 smoke tasks. |
| **Week 4: Surgical Post-Training (Optional)** | Fix model-specific action syntax/precision bottlenecks | 1. Run failure EDA on hundreds of local tool calls to identify the #1 mechanical error (e.g., `edit_file` spans).<br>2. Train **upper-layer, action-span-masked LoRA / DPO** (`loss=0` on thoughts), gated on held-out NLL/margin.<br>3. Test the adapter **strictly on top of your untouched #1 zero-shot wrapper**. | Don't run full-trajectory SFT on off-policy thoughts, and never change the prompt wrapper at the same time as adding LoRA. |
| **Final 5 Days: Freeze, Replicate & Select** | Beat the Winner's Curse on Private LB | 1. **Freeze prompt & code edits 4–5 days out**.<br>2. Use remaining submission slots to **re-run your top 2 candidates unchanged** (`2–3` draws each) so your Public estimate has error $\sigma / \sqrt{k}$.<br>3. **Final 2-Submission Portfolio**:<br>   • **Slot 1**: Highest **pooled multi-run Public mean** (zero unvalidated edits).<br>   • **Slot 2**: Highest **multi-suite local CV (`N >= 48`)** from a distinct architecture/adapter branch. | Never upload untested "one-line cleanups" in the final 48 hours (`v51`, `v52b`), and never let a 1-task single-draw Public tiebreaker override a 48-task CV winner. |

---

## 6. One-Page Pre-Submission & Final-Selection Checklist

Before uploading **any** `.zip`:
- [ ] Passed static validator (`check_submission.py`), zero unintended `{...}` template braces, deterministic zip permissions.
- [ ] Single-variable diff inspected line-by-line against its parent `.zip` (`diff -u` on `agent.yaml`, `eval_config.yaml`, `sampling.yaml`, `prompts/system.md`).
- [ ] Completed full local CV (`>= 24–48` tasks under production quantized vLLM + `thinking_budget` parity) with **0% untracked workspace file pollution** and safe 12h wall-clock margin.

Before locking your **2 Final Private LB Picks**:
- [ ] Did I average **all** Public LB runs of identical prompts instead of cherry-picking the luckiest single draw?
- [ ] Did any twin re-run drop sharply (`0.18 -> 0.15`), warning that the earlier score was tail luck?
- [ ] Have both final picks actually passed the full multi-suite local CV (or independent multi-run replication) with **zero `"UNMEASURED"` prompt edits**?
- [ ] Are my 2 picks genuinely hedged across distinct failure modes (e.g., `#1` cleanest proven zero-shot + `#2` highest-CV alternative or surgical Edit-LoRA on that exact base)?
