# Annotation merge report

Settings: `--drop-flagged --min-flags 1 --primary-only --per-item 1`
Annotators: Mateusz, Z, karo

## Item count

- Annotated items: **100**
- Items without an accepted irrelevant question: **20**
- Items whose main AttackViz question was flagged (min 1 flag): **30** (dropped)
- Items with both problems: 18
- **Final items: 68** (136 questions)

## Why items were dropped

| reason | items |
|---|---|
| main question flagged; no accepted irrelevant question | 18 |
| main question flagged | 12 |
| no accepted irrelevant question | 2 |

## Flags on AttackViz questions

39 flagged questions in total (main and other AttackViz questions on the same chart).

| reason | other AttackViz question | main question |
|---|---|---|
| can't be answered from the chart | 3 | 12 |
| not really affected by this misleader | 1 | 7 |
| other | 2 | 0 |
| question ambiguous or badly worded | 1 | 7 |
| wrong gold answer | 4 | 6 |

## Final items per misleader

| misleader | annotated | final | dropped |
|---|---|---|---|
| 3d | 9 | 6 | 3 |
| dual_axis | 9 | 7 | 2 |
| inappropriate_axis_range | 9 | 7 | 2 |
| inappropriate_item_order | 9 | 6 | 3 |
| inappropriate_use_of_line | 9 | 3 | 6 |
| inappropriate_use_of_log_scale | 9 | 3 | 6 |
| inappropriate_use_of_stacked | 9 | 6 | 3 |
| ineffective_color_scheme | 9 | 8 | 1 |
| inverted_axis | 9 | 8 | 1 |
| misrepresentation | 10 | 7 | 3 |
| truncated_axis | 9 | 7 | 2 |

## Final items per question class (of the relevant question)

| question_class | annotated | final | dropped |
|---|---|---|---|
| arithmetic | 17 | 8 | 9 |
| comparison | 18 | 16 | 2 |
| compound | 18 | 16 | 2 |
| data_retrieval | 30 | 19 | 11 |
| min_max | 17 | 9 | 8 |

Files: `poc_qa.csv` (final dataset), `item_status.csv` (every item, kept or not, with reason), `incomplete_items.csv` (dropped items), `flagged_questions.csv`, `overlap_review.csv`.
