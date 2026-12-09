# Automated experiments · current status

The experiments branch adds the automated RQ4 workflow, tutorials, and recorded development runs. The repository has fixed manifests for **10 development papers, 40 main held-out papers, and 10 D1-enriched held-out papers**. Current automated results come from the development set and controlled examples. The held-out methods comparison and accuracy against adjudicated references remain pending.

The [experiment guide](README.md) lists the available methods and notebooks. The [OpenSpec change](../../openspec/changes/pilot-automated-experiments/proposal.md), [initial review](initial_evaluation_review.md), and [pre-implementation inventory](PRE_IMPLEMENTATION_STATUS.md) preserve the design and starting point.

## What the pilot showed

- **S1 has limited criterion coverage.** It returned COMPLETE for L on four papers and UNCLEAR for the other 36 paper–criterion pairs. It still found dataset-source cues in nine papers and numeric-setting cues in seven. The controlled cases show why these cues need evidence checks. A number from a search sweep can rank above the actual final setting.
- **S2 varied across seeds and page order.** On the original paper, four Qwen runs gave ABSENT and one gave PARTIAL for L. After reversal, all five gave COMPLETE. The position probe returned ABSENT for all 15 calls despite explicit evidence. [S2 pilot record](results/s2-seeded-qwen-pilot.json)
- **S3 can retrieve helpful evidence and still issue a contradictory label.** In [21 recorded Qwen2.5-1.5B replies](results/s3-pilot-repeats.json) for L, D, E, and H on one development paper, every JSON and citation-ID check passed. Every reply returned ABSENT with IDs listed as supporting evidence. For L on 2023.acl-long.489, the supplied passages included the dedicated heading and the restriction to English-language experiments. A valid citation ID confirms provenance. Relevance and the verdict require separate checks.
- **Longer windows did not change the L verdict in this case.** The controlled comparison kept the anchors, prompts apart from the supplied text, model, and seeds fixed. Expanded windows added 192 input tokens for BM25 and 372 for hybrid retrieval. All six paired comparisons retained ABSENT. Evidence choices varied across some repeated runs even when labels agreed.
- **Retrieval needs its own evaluation.** The example for E-b shows a retrieved passage about Mechanical Turk qualifications instead of hyperparameter search. The documented windows and replies make it possible to distinguish retrieval errors from label errors on the development data.

- **S4 returned ABSENT for L, D, and E on the first paper**, agreeing with S3-BM25 in all three valid pairs. Its H response reached the token limit. Two S4 responses were saved on a second paper before the run stopped. The stride-90 context check covered all 40 S4 prompts. [S4 pilot record](results/s4-qwen-pilot.json)

## Evaluation handoff

The [RQ4 plan](README.md#rq4-experiment-plan) specifies the frozen input scope, held-out splits, metrics, and evidence review. Accuracy scoring awaits adjudicated labels for the same scope.
