# Read-only review, 2026-12-01
Reviewed current8B task_plan, notes, RUN_STATUS, final report, actual bootstrap adapter_config, vLLM evaluator,
score wrapper and underlying scorer, fixed public data allocation, environment package metadata and baseline registry.
Startup protocol.json/base.json fields are partly stale. Completed artifacts and final report take precedence.

Confirmed r32/alpha64 seven-projection 87,293,952-parameter adapters;3 capability seeds,1 communication seed;
3 generations of128-step updates. META used8 eligible batches,16 full temporary chains,219 preference pairs,
79 reversed labels across3 batches,32 outer updates. Shared cost is separate.

Old9B registry namesκ6 and32M/64M caps, superseded for8B.
Owner records sometimes include multiple control arms. Attribution to one deployable method is pending.
No matched-compute claim is made.

Evaluator portability changes only remove internal paths/imports. Scoring and inference protocol retained.
Local checks cover syntax, data counts, memory planner fixtures and command entries.
Remote CPU regression on an existing frozen Rlearn G3 prediction covered all1718 queries: every per-query correct value and all four summaries exactly matched the original scorer. No new prediction or GPU work was used.
No baseline training was run for this handoff. Native baseline8B training remains integration work.
