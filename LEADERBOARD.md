# Gemma 4 Developer Agent — Local Benchmark Leaderboard

> Standardized evaluation of Gemma 4 developer agent candidates on verified SWE-bench tasks under official 360s/task competition constraints.

## Overall Leaderboard

| Rank | Model / Configuration | Suite | Resolution Rate | Resolved | Avg Time / Task | Timeouts (>360s) | Avg Turns | Last Evaluated |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| #1 | **v40_heldout12** | `custom` | **91.7%** | 11/12 | 141.8s | 0 | 7.2 | 2026-11-14 22:31:16 |
| #2 | **v19_hill_climbed** | `climb_12_cross` | **66.7%** | 8/12 | 237.9s | 4 | 9.0 | 2026-10-29 21:14:26 |
| #3 | **v16_phased_edit_enforcement** | `smoke_3` | **66.7%** | 2/3 | 215.5s | 0 | 13.0 | 2026-10-28 19:01:54 |
| #4 | **v40_budget_surgical_v2** | `core_12` | **66.7%** | 8/12 | 366.1s | 3 | 12.2 | 2026-11-14 03:13:21 |
| #5 | **v44_v40_surgical_v3** | `core_12` | **66.7%** | 8/12 | 395.7s | 4 | 12.7 | 2026-11-15 18:26:00 |
| #6 | **v17_hill_climbed** | `climb_11` | **63.6%** | 7/11 | 158.7s | 1 | 8.4 | 2026-10-29 07:28:00 |
| #7 | **v52b_v40_surgical_clean240** | `core_12` | **58.3%** | 7/12 | 362.3s | 4 | 11.2 | 2026-11-29 00:55:46 |
| #8 | **v41_budget_surgical_v3** | `core_12` | **58.3%** | 7/12 | 412.3s | 5 | 12.8 | 2026-11-15 02:01:39 |
| #9 | **v18_hill_climbed** | `climb_12_expanded` | **50.0%** | 6/12 | 197.2s | 2 | 9.1 | 2026-10-29 13:26:00 |
| #10 | **v17_hill_climbed** | `climb_12_expanded` | **50.0%** | 6/12 | 225.4s | 3 | 10.3 | 2026-10-29 09:05:00 |
| #11 | **v39_budget_surgical** | `core_12` | **50.0%** | 6/12 | 417.1s | 4 | 13.8 | 2026-11-14 01:51:56 |
| #12 | **v43_v40_kaggle_armor** | `core_12` | **50.0%** | 6/12 | 437.0s | 5 | 12.7 | 2026-11-15 16:58:34 |
| #13 | **v35_compaction2048_lean6_lora** | `core_12` | **50.0%** | 6/12 | 438.6s | 6 | 12.6 | 2026-11-11 12:02:58 |
| #14 | **v48-patchsmith-v11-edit-lora** | `core_12` | **50.0%** | 6/12 | 530.6s | 6 | 11.8 | 2026-11-21 09:05:09 |
| #15 | **v37_v23_restored_plus_tailguard** | `core_12` | **50.0%** | 6/12 | 540.4s | 6 | 13.3 | 2026-11-14 00:21:00 |
| #16 | **v18_hill_climbed** | `external_hf_py312` | **41.7%** | 5/12 | 346.8s | 6 | 12.3 | 2026-10-29 15:46:00 |
| #17 | **v34_clean024_mandatory_verify_anchor** | `core_12` | **41.7%** | 5/12 | 416.6s | 6 | 12.4 | 2026-11-11 10:26:45 |
| #18 | **v40_nearmiss_hard12** | `custom` | **41.7%** | 5/12 | 448.4s | 5 | 12.7 | 2026-11-15 00:28:16 |
| #19 | **v49-patchsmith-v11-edit-dpo** | `core_12` | **41.7%** | 5/12 | 490.2s | 7 | 10.7 | 2026-11-21 18:33:34 |
| #20 | **v40_budget_surgical_v2_sympy12** | `custom` | **41.7%** | 5/12 | 502.3s | 7 | 14.1 | 2026-11-15 21:43:42 |
| #21 | **v47-patchsmith-v11-pinned40** | `core_12` | **41.7%** | 5/12 | 509.6s | 7 | 13.5 | 2026-11-21 10:54:18 |
| #22 | **v44_v40_surgical_v3** | `custom` | **33.3%** | 4/12 | 403.4s | 4 | 13.1 | 2026-11-15 19:54:50 |
| #23 | **v42_patchsmith_surgical** | `core_12` | **33.3%** | 4/12 | 469.3s | 8 | 12.5 | 2026-11-15 15:22:34 |
| #24 | **v46_patchsmith_lora** | `core_12` | **33.3%** | 4/12 | 529.2s | 8 | 14.5 | 2026-11-18 23:04:51 |
| #25 | **v49_patchsmith_v11_edit_dpo_smoke3_thinking** | `smoke_3` | **33.3%** | 1/3 | 2008.0s | 2 | 11.7 | 2026-11-21 20:52:22 |
| #26 | **v45_exp021_surgical_smoke3_thinking** | `smoke_3` | **33.3%** | 1/3 | 2309.5s | 2 | 12.0 | 2026-11-17 11:46:49 |
| #27 | **v41_nearmiss_hard12** | `custom` | **25.0%** | 3/12 | 382.6s | 4 | 13.3 | 2026-11-15 03:25:10 |
| #28 | **v51_zeroshot_240_c28** | `core_12` | **25.0%** | 3/12 | 477.4s | 9 | 13.2 | 2026-11-24 00:25:39 |
| #29 | **v38_patchsmith_v9_tailguard** | `core_12` | **25.0%** | 3/12 | 501.3s | 9 | 11.5 | 2026-11-13 22:25:40 |
| #30 | **v19_hill_climbed** | `core_60` | **23.3%** | 14/60 | 294.0s | 38 | 11.3 | 2026-10-30 01:50:22 |
| #31 | **v16_phased_edit_enforcement** | `core_60` | **20.0%** | 12/60 | 350.9s | 33 | 12.6 | 2026-10-29 01:35:00 |
| #32 | **v44_v40_surgical_v3_sympy12_thinking** | `custom` | **16.7%** | 2/12 | 723.4s | 10 | 6.3 | 2026-11-17 00:40:53 |
| #33 | **v42_patchsmith_surgical_thinking** | `core_12` | **8.3%** | 1/12 | 660.9s | 11 | 5.8 | 2026-11-16 22:08:13 |
| #34 | **gemma-4-12b-sft-v6** | `smoke_3` | **0.0%** | 0/3 | 146.3s | 0 | 20.0 | 2026-10-19 08:47:43 |
| #35 | **v10_lean_thinking** | `smoke_3` | **0.0%** | 0/3 | 269.2s | 1 | 15.0 | 2026-10-25 11:08:51 |

## Benchmark Suites
- **`smoke_3`**: 3 representative tasks across core repositories (`psf/requests`, `fastapi/fastapi`, `Textualize/rich`) for rapid timeout verification and regression testing.
- **`core_12`**: 12 balanced tasks (4 Requests, 4 FastAPI, 4 Rich) providing a high-confidence local signal.

## Latest Evaluation Run Details
**Run ID**: `v52b_v40_surgical_clean240_core_12_2026-11-29 00:55:46`  
**Model**: `v52b_v40_surgical_clean240` | **Suite**: `core_12`  

| Instance ID | Repository | Status | Resolved | Duration (s) | Turns | Tool Calls | Patch Size |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `requests_7205` | `psf/requests` | `RESOLVED` | ✅ PASS | 183.96s | 8 | 8 | 503 B |
| `requests_7433` | `psf/requests` | `RESOLVED` | ✅ PASS | 83.84s | 5 | 5 | 584 B |
| `requests_7502` | `psf/requests` | `TIMEOUT` | ❌ FAIL | 494.53s | 12 | 12 | 0 B |
| `requests_7505` | `psf/requests` | `RESOLVED` | ✅ PASS | 158.63s | 9 | 9 | 1049 B |
| `fastapi_11194` | `fastapi/fastapi` | `RESOLVED_ANYTIME` | ✅ PASS | 494.86s | 15 | 15 | 841 B |
| `fastapi_11355` | `fastapi/fastapi` | `NO_PATCH` | ❌ FAIL | 423.08s | 28 | 28 | 0 B |
| `fastapi_12942` | `fastapi/fastapi` | `TIMEOUT` | ❌ FAIL | 629.38s | 12 | 12 | 0 B |
| `fastapi_13537` | `fastapi/fastapi` | `RESOLVED` | ✅ PASS | 385.71s | 6 | 6 | 828 B |
| `rich_2725` | `Textualize/rich` | `TIMEOUT` | ❌ FAIL | 588.32s | 9 | 9 | 0 B |
| `rich_2943` | `Textualize/rich` | `RESOLVED` | ✅ PASS | 164.96s | 9 | 9 | 400 B |
| `rich_3006` | `Textualize/rich` | `RESOLVED` | ✅ PASS | 202.49s | 13 | 13 | 558 B |
| `rich_3052` | `Textualize/rich` | `TIMEOUT` | ❌ FAIL | 537.39s | 8 | 8 | 1741 B |
