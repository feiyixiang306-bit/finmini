"""Task-weighted and example-weighted accuracy for financial text models."""
import argparse
import csv
from dataclasses import dataclass
from decimal import Decimal as D, ROUND_HALF_UP
from pathlib import Path

TABLE = Path(__file__).with_name("scores.csv")
VARIANTS = ("zero_shot", "label_sft", "rationale_sft")


@dataclass(frozen=True)
class Benchmark:
    task: str
    domain: str
    n: int
    scores: tuple[D, ...]

    def __post_init__(self):
        if not self.task.strip() or self.domain not in {"sentiment", "direction"} or self.n < 1:
            raise ValueError("Expected a named, nonempty sentiment or direction task")
        if len(self.scores) != len(VARIANTS) or any(
            not v.is_finite() or not 0 <= v <= 100 for v in self.scores
        ):
            raise ValueError("Expected three percentages in [0, 100]")


def load(path=TABLE):
    with Path(path).open(encoding="utf-8-sig", newline="") as f:
        rows = [Benchmark(r["task"], r["domain"], int(r["n"]),
                          tuple(D(r[k]) for k in VARIANTS)) for r in csv.DictReader(f)]
    if len({r.task for r in rows}) != len(rows) or not rows:
        raise ValueError("Each benchmark must appear exactly once")
    return rows


def average(rows, by_count=False):
    weights = [r.n if by_count else 1 for r in rows]
    if not weights:
        raise ValueError("At least one benchmark is required")
    return tuple(sum(v * w for v, w in zip(column, weights)) / sum(weights)
                 for column in zip(*(r.scores for r in rows)))


def mixture(rows, share):
    """Set total direction weight. Preserve relative sample sizes within each domain."""
    share = D(str(share))
    if not share.is_finite() or not 0 <= share <= 1:
        raise ValueError("Direction share must be in [0, 1]")
    sent, move = (average([r for r in rows if r.domain == d], True)
                  for d in ("sentiment", "direction"))
    return tuple((1 - share) * s + share * m for s, m in zip(sent, move))


def display(values):
    return " ".join(f"{v.quantize(D('0.1'), rounding=ROUND_HALF_UP):>11}%" for v in values)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, default=TABLE)
    parser.add_argument("--direction-share", type=D, help="Fraction of stock-direction examples")
    args = parser.parse_args()
    rows = load(args.table)
    print(f"{'Task':<21} {'n':>6}    Zero-shot    Label SFT   Rationale")
    for r in rows:
        print(f"{r.task:<21} {r.n:>6} {display(r.scores)}")
    print(f"{'Equal task weights':<28} {display(average(rows))}")
    print(f"{'By count (approx.)':<28} {display(average(rows, True))}")
    if args.direction_share is not None:
        try:
            scores = mixture(rows, args.direction_share)
        except ValueError as e:
            parser.error(str(e))
        print(f"{'Custom mix (approx.)':<28} {display(scores)}")


if __name__ == "__main__":
    main()
