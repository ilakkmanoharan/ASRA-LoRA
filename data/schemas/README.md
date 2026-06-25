# Dataset schemas (v0)

Each row is JSONL with:

- `dataset` — dataset id
- `instruction` — SFT system/user task string
- `input` — structured context
- `output` — target (string, object, or list)
- `meta` — provenance (episode, file, task id)

## Dataset 1 — action_effect_v0

- **input:** `state_hash`, `action`, `diff_summary`, `num_changed_cells`
- **output:** `no_change` | `small_change` | `large_change` | `repeated_state` | `dead_end` | `terminal_transition`

## Dataset 2 — next_action_v0

- **input:** `frontier_summary`, `last_transitions` (up to 3)
- **output:** action name (`ACTION1`, …)

## Dataset 3 — failure_revision_v0

- **input:** `failed_hypothesis`, `effect_type`, `diff_summary`
- **output:** revision string

## Dataset 4 — submit_postmortem_v0

- **input:** `submission_log`, `score_delta_vs_previous`
- **output:** `{ critique, recommended_changes[] }`

## Dataset 5 — hypothesis_arc_v0

- **input:** `task_id`, `input_grid`, `output_grid`
- **output:** numbered hypothesis list (text)

## Dataset 6 — solution_arc_v0

- **input:** `task_id`, `input_grid`
- **output:** `{ output_grid }`

## Dataset 7 — trace_trajectory_v0

- **input:** episode or ARC task context
- **output:** `{ stages: [...] }` reasoning trace
