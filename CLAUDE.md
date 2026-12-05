# CLAUDE.md

## Workflow
- Keep PLAN.md current: after finishing a task or changing course (design, scope, steps), update PLAN.md in the same turn —
  mark completed items and note what changed. PLAN.md is the living record of project progress and direction.

## Participant data (never in the repo)
- Never add participant information or participant IDs to the git repo: no EIDs, no split/EID lists, no per-subject
  rows (predictions, masks, stop steps, removal steps, keep levels), no raw or preprocessed subject data, no model
  weights or preprocessors fit on subjects. This holds even when the IDs are removed: per-subject rows are participant
  information.
- Only aggregate results go into `code_outputs/`, and only through `common/export_results.py` (whitelist + ID guard).
  Never copy files from the scratch output folders into the repo by hand. Low participant counts in aggregate tables
  (e.g. a keep-level group with n = 2) are fine, as long as there are no IDs or participant-level rows.
- `tests/test_no_participant_data.py` checks `code_outputs/`; run it before committing results.
