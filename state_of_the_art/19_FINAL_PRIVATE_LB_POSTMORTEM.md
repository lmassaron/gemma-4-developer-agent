# Final Post-Mortem: All 38 Kaggle Submissions (Public + Private LB) & Multi-Suite Local CV Retrospective

> **Date**: `2026-12-03` (Post-Competition Reveal)  
> **Competition**: `gemma-4-developer-agent` (*Google – The Gemma 4 Developer Agent Competition*)  
> **Scope**: Complete revealed **Public + Private Leaderboard** results across all **38** official submissions (`Oct 17 – Dec 01, 2026`), global Private LB shakeup context, forensic analysis of the pre-deadline signals that pointed to **`score_022_submission` (`0.18` Private, #1)** and **`submission_v40_budget_surgical_v2` (`0.17` Private, #2)**, and the complete **Multi-Suite Local CV Leaderboard**.

---

## 1. Executive Summary & Competition-Wide Shakeup

### A. Global Private Leaderboard Context
When the competition closed on `2026-12-02`, the entire leaderboard underwent a dramatic regression-to-the-mean shakeup:
- **Pre-deadline Public LB (`N = 58` tasks)**: Over **20 teams were tied at `0.24` (`14/58`)**, followed by dozens at `0.22` (`13/58`).
- **Revealed Final Private LB (`N ≈ 60` tasks)**: Almost the entire `0.24` Public LB cluster collapsed below `0.20`:
  - **`#1` Overall**: `Yurnero` — **`0.34`** (`2026-12-01`)
  - **`#2–#4` Overall**: `zegggg` (`Oct 23`), `Frank G.` (`Nov 17`), `SkyeWalk` (`Nov 28`) — **`0.22`**
  - **`#5–#20` Overall**: 16 teams tied — **`0.20`**
- **What our best submission achieved**: Our untouched Patchsmith V7 control **`score_022_submission` (`ref 58582549`) scored `0.18` on Private LB** (rising `+0.01` above its `0.17` Public draw) — **just 1 solved task (`~0.017`) behind Top-20 (`0.20`)**, followed immediately by our local multi-suite champion **`submission_v40_budget_surgical_v2` (`ref 58342236`) at `0.17` Private LB** (`0.00` shakeup).
- **What went wrong in final selection**: Instead of selecting `score_022_submission` (`0.18` Private) + `v40_budget_surgical_v2` (`0.17` Private), we chased single-draw `0.18` Public peaks (`v45_exp021_surgical` -> **`0.12` Private**, `v23_zero_shot_sota` -> **`0.15` Private**) and late unvalidated variants (`v52a` -> **`0.13` Private**, `v53` -> **`0.12` Private**).

---

## 2. Were There Pre-Deadline Signals Pointing to `score_022_submission` and `v40`?

**Yes — four concrete, quantitative signals existed in our data before final selection closed:**

### Signal 1: Pooled Multi-Run Public Mean Favored `score_022_submission` (`0.198`) Over `v45` (`0.165`) — and `v52a` (`0.15`) Was a Live Warning
At `temperature: 0.2` on `N = 58` public tasks, single-submission binomial noise has $\sigma = \sqrt{p(1-p)/58} \approx 0.05$ (`±2.9` tasks, or `±0.05` LB). A `0.01` gap (`0.18` vs `0.17`) is **1 single task (`11/58` vs `10/58`)**.

Pooling **all independent Kaggle Public LB draws of identical prompts** reversed the apparent `0.18 > 0.17` ordering:
- **`score_022_submission` (`exp021` verbatim)**:
  - External upstream draw (`notebook_artifacts/active_agent.json` `"parent_public_lb": 0.22`): **`0.22`** (`13/58`)
  - Our variance-control draw (`ref 58582549`, Nov 19): **`0.17`** (`10/58`)
  - **2-run pooled Public mean**: **`23 / 116 = 0.198` (`~0.20`)**
- **`v45_exp021_surgical` prompt**:
  - Run 1 (`v45`, `ref 58471396`, Nov 17): **`0.18`** (`11/58`)
  - Run 2 (`v52a`, `ref 59144356`, Nov 30 — **byte-identical `prompts/system.md`**, changing only `timeout_seconds: 60 -> 240`): **`0.15`** (`9/58`)
  - **2-run pooled Public mean**: **`20 / 116 = 0.172` (`~0.165` displayed)**

When `v52a` returned **`0.15` on Nov 30** (two days before deadline), it directly demonstrated that `v45`'s `0.18` had been a lucky upward Public draw rather than a true gain over `exp021`. Private LB confirmed both draws (`v45 = 0.12`, `v52a = 0.13`, vs `score_022_submission = 0.18`).

### Signal 2: `v45` Grafted an Explicitly `"UNMEASURED"` Edit Rule (`exp022`) That Weakened Flexible-Match Recovery
In `notebook_artifacts/metrics.json`, the upstream metadata for `exp022` (the edit rule we merged into `exp021` in `scripts/package_v45_candidate.py`) explicitly stated:
- `"quality_status": "UNMEASURED"`
- `"competition_submission_status": "NOT_SUBMITTED"`

Specifically, `score_022_submission` (`exp021`) instructed:
> *"After a failed or flexible match, read the affected span or returned diff and correct the next replacement. Do not repeat the same failing payload."*

`v45` replaced that paragraph with:
> *"If edit_file returns status: ok, do not repeat it, regardless of strategy. Only after an error, inspect the current span and correct the payload."*

Deleting the **flexible-match diff check** meant that whenever `edit_file` succeeded (`status: ok`) via fuzzy/indentation-shifted matching at the wrong site, the model was instructed not to touch it again unless an explicit error occurred. Compounding this, neither `score_022_submission` nor `v45` was ever benchmarked on `core_12` or `heldout_12` (`v45` only ran `1/3` on `smoke_3`).

### Signal 3: Single-Execution Public/Private Split Mechanics ("Winner's Curse")
Each Kaggle submission executed **one** stochastic (`T = 0.2`) evaluation trajectory across all ~118 hidden tasks, splitting that single frozen run into `58` Public tasks and `~60` Private tasks:
- Picking the highest Public LB row out of a cluster of `0.15–0.18` siblings (`v45 = 0.18`, `v23 = 0.18`, `v42 = 0.18`) systematically conditioned on **positive Public-half noise**, producing sharp Private mean-reversion (`v45: 0.18 -> 0.12`, `v23: 0.18 -> 0.15`, `v42: 0.18 -> 0.15`).
- Conversely, `score_022_submission` had a `0.22` external prior and an unlucky `0.17` Public split on our run — zero positive Public selection bias — and rebounded to **`0.18` Private**.

### Signal 4: Overriding 48-Task Multi-Suite Local CV (`v40`, `29/48 = 60.4%`) for a 1-Task Public Tiebreaker
Within our Call-Paced zero-shot branch:
- **`submission_v40_budget_surgical_v2`** had **by far the deepest local validation in the project** (`8/12` `core_12`, `11/12` `heldout_12`, `5/12` `nearmiss_hard12`, `5/12` `sympy12` = **`29/48 = 60.4%`**) and held rock-steady at **`0.17` Public -> `0.17` Private (`0.00` delta)**.
- **`submission_v23_zero_shot_sota`** had **0 local CV runs** on `core_12`/`heldout_12`, was chosen over `v40` solely because `0.18 > 0.17` by 1 Public task, and dropped to **`0.15` Private (`-0.03` delta)**.

---

## 3. Master Ledger of All 38 Kaggle Submissions (Public + Private LB)

### A. Summary Statistics Across All 38 Submissions
- **Total submissions**: `38` (`32` scored `> 0.00` on Public LB, `3` scored `0.00`, `3` errored/timed out).
- **Best Private LB**: **`0.18`** (`score_022_submission`, `ref 58582549`).
- **Second-Best Private LB**: **`0.17`** (`submission_v40_budget_surgical_v2`, `ref 58342236`).
- **Tied Third-Best Private LB (`0.15`, 8 submissions)**: `v23_zero_shot_sota`, `v42_patchsmith_surgical`, `simply 31B`, `v48_safe28`, `v49_safe28`, `v29_fastpaced_attn_svd`, `v30_tuned_attn_lora`, `v13_non_empty_patch_enforced`.
- **Mean `Private - Public` Shakeup (across 32 non-zero runs)**: **`-0.0156`** (`Public` mean `0.1484` -> `Private` mean `0.1328`).
  - Runs displaying **`0.18` Public (`n=3`)** averaged **`-0.040` shakeup** (`0.18 -> 0.140` Private).
  - Runs displaying **`0.17` Public (`n=8`)** averaged **`-0.025` shakeup** (`0.17 -> 0.145` Private — beating the `0.18` Public group on average, led by `score_022 = 0.18` and `v40 = 0.17`!).

### B. Complete 38-Submission Chronological & Private-Ranked Ledger

| # | Priv Rank | Kaggle Ref | Date (UTC) | Public LB | **Private LB** | Delta | Submission Description / Name | LoRA | Tools | Calls | Min | `timeout_s` | `max_out` | `tb` | Pin Issue | Local CV |
| :-: | :-: | :---: | :--- | :---: | :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 15 | `59216901` | `2026-12-01 17:36` | `0.13` | **`0.12`** | `-0.01` | `submission_v53_flexonafft_v2_lean6` | No | 6 | 28 | 8 | 240 | 8192 | 4096 | No | — |
| 2 | 11 | `59144356` | `2026-11-30 06:54` | `0.15` | **`0.13`** | `-0.02` | `submission_v52a_v45_timeout240` | No | 6 | 28 | 8 | 240 | 8192 | 4096 | No | `1/3` (`smoke_3`*) |
| 3 | 15 | `59072257` | `2026-11-28 22:38` | `0.13` | **`0.12`** | `-0.01` | `submission_v52b_v40_surgical_clean240` | No | 6 | 28 | 8 | 240 | 8192 | 4096 | No | `7/12` `core_12` |
| 4 | 11 | `58965623` | `2026-11-26 20:52` | `0.13` | **`0.13`** | `0.00` | `submission_v47_safe28` | No | 6 | 28 | 8 | 60 | 6144 | 4096 | Yes | `5/12` (`v47` 40c) |
| 5 | **3** | `58874144` | `2026-11-25 07:18` | `0.13` | **`0.15`** | **`+0.02`** | `submission_v48_safe28` (Edit-Only SFT LoRA) | 90m (`s=1.0`) | 6 | 28 | 8 | 60 | 6144 | 4096 | Yes | `6/12` (`v48` 40c) |
| 6 | 32 | `58796463` | `2026-11-23 21:49` | `0.03` | **`0.00`** | `-0.03` | `submission_v51_zeroshot_240_c28` | No | 6 | 28 | 8 | 240 | 8192 | 4096 | Yes | `3/12` `core_12` |
| 7 | **3** | `58714754` | `2026-11-22 09:46` | `0.13` | **`0.15`** | **`+0.02`** | `submission_v49_safe28` (Edit-Only DPO LoRA) | 90m (`s=1.0`) | 6 | 28 | 8 | 60 | 6144 | 4096 | Yes | `5/12` (`v49` 40c) |
| 8 | ERR | `58637088` | `2026-11-20 21:50` | `ERR` | **`ERR`** | — | `submission_v47_patchsmith_v11_pinned40` | No | 6 | **40** | 8 | 60 | 8192 | 4096 | Yes | `5/12` `core_12` |
| **9** | **1** | **`58582549`** | **`2026-11-19 22:57`** | **`0.17`** | **`0.18`** | **`+0.01`** | **`score_022_submission` (`exp021` verbatim)** | **No** | **6** | **28** | **8** | **60** | **8192** | **4096** | **No** | **`0.22` ext. LB** |
| 10 | 15 | `58527550` | `2026-11-18 22:31` | `0.15` | **`0.12`** | `-0.03` | `submission_v46_patchsmith_lora` | 410m (`s=0.5`) | 6 | 28 | 8 | 60 | 8192 | 4096 | No | `4/12` `core_12` |
| 11 | 15 | `58471396` | `2026-11-17 14:12` | `0.18` | **`0.12`** | **`-0.06`** | `submission_v45_exp021_surgical` | No | 6 | 28 | 8 | 60 | 8192 | 4096 | No | `1/3` (`smoke_3`*) |
| 12 | **3** | `58412106` | `2026-11-16 02:49` | `0.18` | **`0.15`** | `-0.03` | `submission_v42_patchsmith_surgical` | No | 6 | 28 | 8 | 60 | 8192 | 4096 | No | `4/12` `core_12` |
| **13** | **2** | **`58342236`** | **`2026-11-14 12:00`** | **`0.17`** | **`0.17`** | **`0.00`** | **`submission_v40_budget_surgical_v2`** | **No** | **6** | **28** | **8** | **240** | **8192** | **4096** | **No** | **`29/48` (`60.4%`)** |
| 14 | 15 | `58321577` | `2026-11-13 21:28` | `0.17` | **`0.12`** | `-0.05` | `submission_v37_v23_restored_plus_tailguard` | No | 6 | 28 | 8 | 120 | 8192 | 4096 | No | `6/12` `core_12` |
| 15 | 15 | `58271705` | `2026-11-12 11:47` | `0.10` | **`0.12`** | `+0.02` | `submission_v34_clean024_mandatory_verify_anchor` | No | 9 | 28 | 8 | 240 | 8192 | 4096 | No | `5/12` `core_12` |
| 16 | ERR | `58251164` | `2026-11-11 21:44` | `ERR` | **`ERR`** | — | `submission_v35_compaction2048_lean6_lora` | 101M (`s=0.25`) | 6 | 28 | 8 | 240 | 6144 | 2048 | No | `6/12` `core_12` |
| 17 | 11 | `58188268` | `2026-11-10 05:39` | `0.17` | **`0.13`** | `-0.04` | `submission_v32_zero_shot_ap_bssr` | No | 6 | 28 | 8 | 240 | 8192 | 4096 | No | `6/12` `core_12` |
| 18 | 28 | `58156967` | `2026-11-09 08:05` | `0.12` | **`0.10`** | `-0.02` | `submission_v31_full_rank6_svd` | 175M | 9 | 28 | 6 | 240 | 8192 | 2048 | No | `2/12` (`v28` r6) |
| 19 | **3** | `58123099` | `2026-11-08 09:50` | `0.13` | **`0.15`** | **`+0.02`** | `submission_v30_tuned_attn_lora` | 86M | 9 | 28 | 6 | 240 | 8192 | 2048 | No | `3/12` `core_12` |
| 20 | 11 | `58087214` | `2026-11-07 09:23` | `0.12` | **`0.13`** | `+0.01` | `submission_v25_patched_rank8_attn` | 86M | 9 | 28 | 6 | 240 | 8192 | 2048 | No | `3/12` `core_12` |
| 21 | **3** | `58042678` | `2026-11-06 02:40` | `0.15` | **`0.15`** | `0.00` | `submission_v29_fastpaced_attn_svd` | 86M | 9 | 28 | 6 | 240 | 8192 | 2560 | No | `2/12` `core_12` |
| 22 | 15 | `58006512` | `2026-11-05 02:30` | `0.15` | **`0.12`** | `-0.03` | `submission_v27_patched_attn_lora` | 86M | 9 | 28 | 6 | 240 | 8192 | 2048 | No | — |
| 23 | 11 | `57980381` | `2026-11-04 09:53` | `0.17` | **`0.13`** | `-0.04` | `submission_v26_zero_shot_top_tier` | No | 9 | 28 | 8 | 240 | 8192 | 4096 | No | — |
| 24 | 32 | `57956396` | `2026-11-03 17:59` | `0.00` | **`0.00`** | `0.00` | `submission_v24_rank4_svd.zip` | 128M (`s=2.0`) | 6 | 28 | 8 | 240 | 8192 | 4096 | No | `3/12` `core_12` |
| 25 | **3** | `57899289` | `2026-11-02 07:09` | `0.18` | **`0.15`** | `-0.03` | `submission_v23_zero_shot_sota` | No | 9 | 28 | 8 | 240 | 8192 | 4096 | No | — |
| 26 | 32 | `57862498` | `2026-11-01 06:20` | `0.00` | **`0.00`** | `0.00` | `submission_v21_lora` | 509M (`s=2.0`) | 6 | 28 | 8 | 240 | 8192 | 4096 | No | `4/12` `core_12` |
| 27 | 15 | `57818404` | `2026-10-30 22:34` | `0.17` | **`0.12`** | `-0.05` | `submission_v20_budget_fit_anytime` | No | 6 | 28 | 8 | 240 | 8192 | 4096 | No | — |
| 28 | 28 | `57784414` | `2026-10-29 22:56` | `0.15` | **`0.10`** | `-0.05` | `submission_v19_hill_climbed` | No | 9 | 28 | 5.5 | 240 | 8192 | 1536 | No | `14/60` `core_60` |
| 29 | 32 | `57749106` | `2026-10-28 21:26` | `0.00` | **`0.00`** | `0.00` | `submission_v16_phased_edit_enforcement` | No | 6 | 28 | 7.5 | 210 | 6144 | 3584 | `{arguments}` | `12/60` `core_60` |
| 30 | 15 | `57711834` | `2026-10-27 19:48` | `0.13` | **`0.12`** | `-0.01` | `submission_v11_targeted_playbooks_inline_edit` | No | 9 | 32 | 5.5 | 120 | 8192 | 1536 | No | — |
| 31 | **3** | `57662971` | `2026-10-26 10:25` | `0.13` | **`0.15`** | **`+0.02`** | `submission_v13_non_empty_patch_enforced` | No | 9 | 30 | 5.5 | 90 | 4096 | 1536 | No | — |
| 32 | 11 | `57628121` | `2026-10-25 11:26` | `0.15` | **`0.13`** | `-0.02` | `submission_v10_lean_thinking_decisive` | No | 9 | 32 | 5.5 | 120 | 8192 | 1536 | No | `0/3` `smoke_3` |
| 33 | 28 | `57585751` | `2026-10-24 06:49` | `0.13` | **`0.10`** | `-0.03` | `Submission v3 fixed` | No | 6 | 16 | 4.5 | 90 | 2048 | 1024 | No | — |
| 34 | ERR | `57564157` | `2026-10-23 14:44` | `ERR` | **`ERR`** | — | `submission_v5_gemma4_12b_prompt` (`12B`) | No | 6 | 16 | 4.5 | 90 | 2048 | 1024 | No | — |
| 35 | **3** | `57420864` | `2026-10-20 03:54` | `0.17` | **`0.15`** | `-0.02` | `simply 31B` | No | 6 | 28 | 8 | 240 | 8192 | 4096 | No | — |
| 36 | 28 | `57385165` | `2026-10-19 06:08` | `0.15` | **`0.10`** | `-0.05` | `Gemma 4 31b SFT` (`v4`) | 467M | 6 | 28 | 8 | 240 | 8192 | 4096 | No | — |
| 37 | 11 | `57346958` | `2026-10-18 08:38` | `0.17` | **`0.13`** | `-0.04` | `v3: Call-paced single agent...` | No | 9 | 28 | 8 | 240 | 8192 | 4096 | No | — |
| 38 | 11 | `57314856` | `2026-10-17 14:37` | `0.13` | **`0.13`** | `0.00` | `Contract-first single agent...` (`v2`) | No | 9 | 28 | 8 | 240 | 8192 | 4096 | No | — |

---

## 4. Multi-Suite Local CV Leaderboard

All local benchmark artifacts reside in `state_of_the_art/benchmarks_data/`. Standard `core_12` / `heldout_12` / `nearmiss_hard12` / `sympy12` runs executed `enable_thinking=False` (`480s` timeout) on `google/gemma-4-31B-it` (`bf16` on local `NVIDIA GB10`); runs marked `*` enabled `thinking_budget=4096`.

### A. 4-Suite (`48`-Task) Multi-Suite Local CV Matrix vs. Kaggle Public & Private LB

| Rank | Candidate | `core_12` | `heldout_12` | `nearmiss_hard12` | `sympy12` | **Pooled Multi-Suite CV** | Public LB | **Private LB** |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| **#1** | **`v40_budget_surgical_v2`** | **`8/12`** (`66.7%`) | **`11/12`** (`91.7%`) | **`5/12`** (`41.7%`) | **`5/12`** (`41.7%`) | **`29 / 48` (`60.4%`)** | `0.17` | **`0.17` (#2)** |
| **#2** | **`v44_v40_surgical_v3`** | **`8/12`** (`66.7%`) | — | `4/12` (`33.3%`) | `2/12`* (`16.7%`) | **`14 / 36` (`38.9%`)** | *(not sub.)* | — |
| **#3** | **`v41_budget_surgical_v3`** | `7/12` (`58.3%`) | — | `3/12` (`25.0%`) | — | **`10 / 24` (`41.7%`)** | *(not sub.)* | — |
| — | `score_022_submission` (`exp021` verbatim) | *not run* | *not run* | *not run* | *not run* | **Unmeasured locally** | `0.17` (`0.22` ext.) | **`0.18` (#1)** |
| — | `v23_zero_shot_sota` | *not run* | *not run* | *not run* | *not run* | **Unmeasured locally** | `0.18` | **`0.15` (#3)** |
| — | `v45_exp021_surgical` / `v52a` | *not run* (`1/3` `smoke_3`*) | *not run* | *not run* | *not run* | **`1 / 3` (`smoke_3` only)** | `0.18` / `0.15` | **`0.12` / `0.13`** |
| — | `v53_flexonafft_v2_lean6` | *not run* | *not run* | *not run* | *not run* | **Unmeasured locally** | `0.13` | **`0.12`** |

### B. Complete `core_12` Leaderboard (`29` Evaluated Candidates, Ranked by Pass Rate & Speed)

| Rank | Candidate (`benchmarks_data/*.json`) | Architecture / Family | `core_12` | Rate | Avg Time | Avg Turns | Public LB | **Private LB** |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| **1** | `v40_budget_surgical_v2` | Zero-shot (Call-Paced) | **`8 / 12`** | **`66.7%`** | **`366.1s`** | `12.2` | `0.17` | **`0.17`** |
| **2** | `v44_v40_surgical_v3` | Zero-shot (Call-Paced) | **`8 / 12`** | **`66.7%`** | `395.7s` | `12.7` | *(not sub.)* | — |
| **3** | `v52b_v40_surgical_clean240` | Zero-shot (`v40` + uncensored `grep`) | `7 / 12` | `58.3%` | `362.3s` | `11.2` | `0.13` | `0.12` |
| **4** | `v41_budget_surgical_v3` | Zero-shot (Call-Paced) | `7 / 12` | `58.3%` | `412.3s` | `12.8` | *(not sub.)* | — |
| **5** | `v39_budget_surgical` | Zero-shot (Call-Paced) | `6 / 12` | `50.0%` | `417.1s` | `13.8` | *(not sub.)* | — |
| **6** | `v43_v40_kaggle_armor` | Zero-shot (Call-Paced) | `6 / 12` | `50.0%` | `437.0s` | `12.7` | *(not sub.)* | — |
| **7** | `v35_compaction2048_lean6_lora` | LoRA (`s=0.25`) | `6 / 12` | `50.0%` | `438.6s` | `12.6` | `ERR` | `ERR` |
| **8** | `v32_zero_shot_ap_bssr` | Zero-shot (Call-Paced) | `6 / 12` | `50.0%` | `468.9s` | `12.8` | `0.17` | `0.13` |
| **9** | `v48-patchsmith-v11-edit-lora` | **Edit-Only SFT LoRA (90 mod)** | `6 / 12` | `50.0%` | `530.6s` | `11.8` | `0.13` (`safe28`) | **`0.15`** (`safe28`) |
| **10** | `v37_v23_restored_plus_tailguard` | Zero-shot (Call-Paced) | `6 / 12` | `50.0%` | `540.4s` | `13.3` | `0.17` | `0.12` |
| **11** | `v34_clean024_mandatory_verify` | Zero-shot (Mandatory verify) | `5 / 12` | `41.7%` | `416.6s` | `12.4` | `0.10` | `0.12` |
| **12** | `v49-patchsmith-v11-edit-dpo` | **Edit-Only DPO LoRA (90 mod)** | `5 / 12` (`5` clean) | `41.7%` | `490.2s` | **`10.7`** | `0.13` (`safe28`) | **`0.15`** (`safe28`) |
| **13** | `v47-patchsmith-v11-pinned40` | Zero-shot (Pinned issue) | `5 / 12` (`1` clean) | `41.7%` | `509.6s` | `13.5` | `0.13` (`safe28`) / `TO` | `0.13` (`safe28`) |
| **14** | `v21_finetuned_lora` | Full SFT LoRA | `4 / 12` | `33.3%` | `260.2s` | `9.6` | `0.00` (`s=2.0`) | `0.00` |
| **15** | `v33_native_causal_lora` | Native Causal LoRA | `4 / 12` | `33.3%` | `443.4s` | `12.6` | *(not sub.)* | — |
| **16** | `v42_patchsmith_surgical` | Zero-shot (Patchsmith) | `4 / 12` | `33.3%` | `469.3s` | `12.5` | `0.18` | **`0.15`** |
| **17** | `v46_patchsmith_lora` | Full-Turn 410-mod LoRA | `4 / 12` | `33.3%` | `529.2s` | `14.5` | `0.15` | `0.12` |
| **18** | `v24_rank4_svd` | SVD LoRA (`r=4`) | `3 / 12` | `25.0%` | `246.6s` | `9.7` | `0.00` (`s=2.0`) | `0.00` |
| **19** | `v25_rank8_attn_svd` | Attn SVD LoRA (`r=8`) | `3 / 12` | `25.0%` | `250.2s` | `9.2` | `0.12` | `0.13` |
| **20** | `v30_tuned_attn_lora` | Tuned Attn LoRA | `3 / 12` | `25.0%` | `261.7s` | `9.3` | `0.13` | **`0.15`** |
| **21** | `v25_rank6_svd` | SVD LoRA (`r=6`) | `3 / 12` | `25.0%` | `281.3s` | `8.9` | *(not sub.)* | — |
| **22** | `v51_zeroshot_240_c28` | Zero-shot (`/tmp` ban bug) | `3 / 12` | `25.0%` | `477.5s` | `13.2` | `0.03` | `0.00` |
| **23** | `v38_patchsmith_v9_tailguard` | Zero-shot (Patchsmith V9) | `3 / 12` | `25.0%` | `501.3s` | `11.5` | *(not sub.)* | — |
| **24** | `v29_fastpaced_attn_svd` | Fast-paced Attn SVD | `2 / 12` | `16.7%` | `271.6s` | `9.7` | `0.15` | **`0.15`** |
| **25** | `v28_full_rank6_svd` | Full SVD (`r=6`) | `2 / 12` | `16.7%` | `273.9s` | `10.3` | `0.12` (`v31`) | `0.10` (`v31`) |
| **26–29** | `v20_lora`, `v20_loopbreaker`, `v28_r8`, `v28_scottweeden` | Early external LoRAs | `1 / 12` | `8.3%` | `248–300s` | `8.3–10.2` | *(not sub.)* | — |

### C. Larger Historical Calibration Suites (`full_129`, `core_60`, `calibration_48`, `calibration_24`)

| Suite | Tasks (`N`) | Candidate | Local Pass Rate | Public LB | **Private LB** |
|---|---:|---|---:|---:|---:|
| `calibration_24` | `24` | `v33_native_causal_lora_ap_bssr` | `11 / 24` (`45.8%`) | *(not sub.)* | — |
| `calibration_48` | `48` | `v22_fastpaced_lora` | `20 / 48` (`41.7%`) | *(not sub.)* | — |
| `core_60` | `60` | `v19_hill_climbed` | `14 / 60` (`23.3%`) | `0.15` | `0.10` |
| `core_60` | `60` | `v16_phased_edit_enforcement` | `12 / 60` (`20.0%`) | `0.00` (`{arguments}` bug) | `0.00` |
| `full_129` | `129` | `v21_finetuned_lora` / `v22_fastpaced_lora` | `17 / 129` (`13.2%`) | `0.00` (`v21`) | `0.00` |
| `full_129` | `129` | `v21_plus_lora` / `v24_rank4_svd` | `14 / 129` (`10.9%`) | `0.00` (`v24`) | `0.00` |
| `full_129` | `129` | `v20_scottweeden` / `v20_loopbreaker` | `11 / 129` (`8.5%`) | *(not sub.)* | — |

### D. What the Local CV Leaderboard Correctly Predicted (and Where It Had Blind Spots)

1. **Within each prompt family, `core_12` tracked Private LB accurately**:
   - **Call-Paced Zero-Shot**: `v40` (`8/12` `core_12` + `11/12` `heldout_12` -> **`0.17` Private**) > `v32` (`6/12` -> `0.13` Private) > `v37` (`6/12`, `540s` -> `0.12` Private) > `v34` (`5/12` -> `0.12` Private) > `v51` (`3/12` -> `0.00` Private). *(Sole local false positive: `v52b` scored `7/12` on smaller `core_12` repos after dropping `':!tests/'` from `git grep | head -n 30`, which flooded top-30 grep hits with test files on larger Kaggle repos.)*
   - **Upper-Layer Edit-Only LoRA (`v48` / `v49` vs `v47`)**: Locally on `core_12`, `v48` (`6/12`) and `v49` (`5/12` clean, `10.7` turns) beat their exact zero-shot control `v47` (`5/12`, only `1` clean, `13.5` turns). On Public LB all three tied at `0.13`, causing us to abandon Edit-LoRA — yet on **Private LB**, **both `v48_safe28` (`0.15`) and `v49_safe28` (`0.15`) beat `v47_safe28` (`0.13`) by `+0.02`**! Had `v48`/`v49` been paired with unpinned `score_022_submission` (`8192` output tokens) instead of `v47_safe28`'s `{problem_description}` + `6144` wrapper, Edit-Span LoRA/DPO likely had real `+0.02` upside above `0.18`.
2. **Cross-family comparison without thinking tokens (`enable_thinking=False`) penalized Patchsmith**:
   - Call-Paced prompts (`v40`) encoded explicit turn-number schedules (`Calls 1–4`, `Calls 5–10`) that functioned without `<thought>` blocks (`8/12`), whereas Patchsmith (`v42 = 4/12`) relies on `thinking_budget: 4096` for self-regulated pacing. Local comparisons must match the exact quantized vLLM + `thinking_budget: 4096` inference regime when comparing across prompt styles.

---

## 5. Concrete Selection Protocol for Future Small-`N` Stochastic Agent Competitions

1. **Pool repeated evaluations of identical prompts**: Never rank a single-draw `0.18` (`11/58`) above a prompt with a `0.20` two-draw pooled mean (`(13+10)/116`), and treat any twin re-run drop (`v52a = 0.15`) as an immediate downgrade of the earlier peak (`v45 = 0.18`).
2. **Never ship unmeasured prompt edits over a proven control without paired local CV**: Require every prompt edit (`v45` over `exp021`, `v52b` over `v40`) to clear a `>= 24`-task paired local benchmark under production inference settings (quantized vLLM with `thinking_budget` enabled).
3. **Two-slot portfolio rule under frozen single-run evaluation**:
   - **Slot 1**: Highest pooled multi-run Public/prior expectation (`score_022_submission` -> **`0.18` Private**).
   - **Slot 2**: Highest multi-suite local CV (`N >= 48`) from a distinct prompt/model family within `1 σ` of the Public leader (`v40_budget_surgical_v2` -> **`0.17` Private**).
