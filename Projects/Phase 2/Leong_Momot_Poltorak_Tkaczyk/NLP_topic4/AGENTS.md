# Project instructions

## Use one working copy for L-b

When the workspace contains both `./NLP_topic4` and `./repo/NLP_topic4`, `./NLP_topic4` is the authoritative working copy for L-b. Make and verify L-b changes there first. Review any existing differences in the Git checkout before mirroring the L-b files into `./repo/NLP_topic4` for commits and publication. In a workspace with only a Git checkout, use that checkout directly.

Keep the L-b implementation, S1 notebooks, and evaluation history in sync before publishing. The history archives and CSVs belong in Git. Full-text pilot outputs stay in the local `POC/experiments/runs/` directories.

## Preserve the S1 evaluation history

When a change can affect S1 predictions or their evaluation, add a stage to [the S1 evaluation history](POC/experiments/evaluation/s1/README.md). This includes changes to document preparation, rules, attribution, aggregation, and ablations. Documentation and refactors that preserve predictions can use the existing stage.

1. Keep previous stages and archives intact. Assign a new stage ID and record the motivation, exact runnable source revision, CLI arguments, input scope, and any aggregation change.
2. Run the new variant on the frozen development inputs in `POC/experiments/evaluation/s1/inputs/pilot.json`. Keep the page digests and sentence IDs aligned when comparing variants. If an input or segmentation change prevents alignment, record that difference in the history.
3. Use `python POC/experiments/evaluation/s1/history.py capture --run <run-directory> --output <new-directory>`. Save the generated snapshot as `POC/experiments/evaluation/s1/archives/<stage-id>.json.gz`. Add the stage to `stages.json` and update the timeline in the evaluation README. Keep full-text runner outputs in the local runs directory.
4. Regenerate the tables with `history.py index`. Verify the stage with `history.py recompute <stage-id>` when its source is available. Report which predictions changed and which checks ran. Label pilot counts as predictions. Report precision, recall, and F1 only against human annotations.

If inputs or an exact source revision are unavailable, record what is pending and why. Add the archive after a real run and distinguish historical replay from execution of source code.
