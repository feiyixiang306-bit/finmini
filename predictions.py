"""Score JSONL predictions. Count invalid model answers as errors, never drop them."""
import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from metrics import load

LABELS = {
    "sentiment": {"positive": 1, "negative": 0},
    "direction": {"rise": 1, "fall": 0, "up": 1, "down": 0, "positive": 1, "negative": 0},
}


def score(records):
    tasks = {r.task: LABELS[r.domain] for r in load()}
    counts = defaultdict(Counter)
    seen = set()
    for row in records:
        task, uid = row["task"], row["id"]
        if task not in tasks or not isinstance(uid, str) or not uid.strip() or (task, uid) in seen:
            raise ValueError("Use a known task and a unique nonempty string ID per task")
        seen.add((task, uid))
        labels = tasks[task]
        gold = labels.get(row["target"].strip().casefold())
        if gold is None:
            raise ValueError(f"Unknown target in {task}, row {uid}")
        value = row["prediction"]
        guess = labels.get(value.strip().casefold()) if isinstance(value, str) else None
        counts[task]["n"] += 1
        counts[task]["correct"] += int(guess == gold)
        counts[task]["invalid"] += int(guess is None)
    if not counts:
        raise ValueError("No predictions")
    per_task = {t: dict(c, accuracy=c["correct"] / c["n"]) for t, c in counts.items()}
    return {
        "tasks": per_task,
        "macro": sum(x["accuracy"] for x in per_task.values()) / len(counts),
        "pooled": sum(x["correct"] for x in counts.values()) / len(seen),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path)
    args = parser.parse_args()
    with args.file.open(encoding="utf-8-sig") as stream:
        print(json.dumps(score(json.loads(line) for line in stream if line.strip()), indent=2))
