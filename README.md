# FinMini · Financial language model evaluation

On financial Q&A, DeepSeek-R1-Distill-Llama-8B improved from 57.6% to 97.7% accuracy with rationale supervision. On the two next-day stock direction tasks, accuracy stayed below 58%. How much does the headline score depend on the mix of tasks?

![Expected accuracy for three model configurations as the share of direction predictions changes](task-mix.png)

The rightmost two benchmarks account for 2,615 of 3,225 examples. Each task contributes a quarter of the equal-weight score, so that score gives much more weight to news and Q&A than their sample counts would suggest.

| Model configuration | FPB | FiQASA | SM-BigData | SM-CIKM | Task mean | By count, approx. |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Zero-shot | 83.5% | 57.6% | 55.0% | 49.3% | 61.4% | 56.6% |
| Label-only QLoRA | 93.1% | 94.5% | 57.1% | 52.2% | 74.2% | 62.3% |
| Rationale SFT | 98.5% | 97.7% | 57.3% | 55.5% | **77.3%** | **64.4%** |
| Examples | 393 | 217 | 1,472 | 1,143 | | 3,225 |

The [input table](scores.csv) uses published percentages rounded to one decimal place. The chart changes the share of stock direction examples while holding relative sample counts and accuracy fixed within each domain. It estimates sensitivity to the evaluation mix. A sentiment classification score alone tells us little about the value of a trading signal.

## Recompute the comparison

Python 3.10+ and the standard library are enough for the analysis and tests. Set `--direction-share` between 0 and 1 to explore a different mix.

```bash
python metrics.py --direction-share 0.5
python -m unittest -v
```

At a 50% share the rationale model scores about 77.4%. The task mean of 77.3% gives the two benchmarks inside each domain equal weight. To regenerate the figure, install Matplotlib and run `python plot.py`.

## Score new predictions

[The scorer](predictions.py) accepts one JSON object per line, with a task name, a string ID, a target and a prediction. [Five synthetic records](example.jsonl) illustrate the format. Use the final label, without an explanation.

```bash
python predictions.py example.jsonl
```

FPB and FiQASA accept positive or negative sentiment. Direction tasks also accept rise/fall and up/down. Invalid predictions count as errors. Invalid targets and duplicate IDs within a task stop evaluation. The example scores 62.5% across tasks and 60% across records.

## Benchmark source

FinMini is a joint project by JiaYi Zhang, JiaYuan Jiang, Yue Yu and YiXiang Fei. The benchmark definitions and task scores come from Tables 2 and 3 of the [team report](https://github.com/jiayuan-jiang/EECS545_project/blob/main/docs/final_report.pdf). This independent evaluation code analyzes the reported scores and accepts new predictions.
