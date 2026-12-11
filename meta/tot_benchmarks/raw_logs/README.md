# Raw ToT Benchmark Logs (`meta/tot_benchmarks/raw_logs/`)

Use this directory to store verbatim responses from **fresh-chat ToT replication trials** across `Arm A`..`Arm D` before foundation model versions drift.

## Workflow (Zero Manual Hash / Token Counting Required)
1. Copy `_TEMPLATE_RUN.md` to e.g. `raw_logs/r2_gemini_arm_a_t01.md` (or `r2_chatgpt_arm_d_t02.md`).
2. Paste the corresponding frozen prompt from `../r2_frozen_bundle/arm_*.md` into a **brand-new chat** with memory/history off.
3. Fill the front-matter metadata (`run_id`, `platform`, `model_label`, `arm_id`, `trial_num`) and paste the model's exact response below `## Raw Response Verbatim`.
4. Register and verify the run automatically:
   ```powershell
   python scripts/log_tot_run.py meta/tot_benchmarks/raw_logs/r2_gemini_arm_a_t01.md
   python scripts/log_tot_run.py --verify
   ```
   `log_tot_run.py` computes `char_count`, `approx_tokens`, `bundle_sha256`, `raw_file_sha256`, and rubric keyword/concept hits, appending or updating `../runs_index.jsonl` idempotently.
