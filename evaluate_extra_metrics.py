import argparse
import csv
from pathlib import Path
from statistics import mean


METHODS = ("No communication", "Random", "Full communication", "PPO")
FIELDS = ("method", "episodes", "successful_merges", "requests_per_episode",
          "mean_steps_to_merge")


def summarize(evaluator, name, model):
    action = evaluator.POLICIES[name]
    requests = []
    merge_steps = []
    for scenario in evaluator.SCENARIOS:
        for seed in evaluator.SEEDS:
            row = evaluator.evaluate_episode(name, action, model, scenario, seed)

            counts = row["requests"]
            asks = int(sum(counts[1:]))
            requests.append(asks)
            if row["success"]:
                steps = asks // 4 if action == "full" else int(sum(counts))
                merge_steps.append(steps)
    return {
        "method": name,
        "episodes": len(requests),
        "successful_merges": len(merge_steps),
        "requests_per_episode": f"{mean(requests):.2f}",
        "mean_steps_to_merge": f"{mean(merge_steps):.2f}" if merge_steps else "N/A",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path("request_policy_smoke.zip"))
    parser.add_argument("--output", type=Path,
                        default=Path("results/extra_metrics_cost_0p1.csv"))
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"{args.output} already exists; choose another --output")
    if not args.model.is_file():
        parser.error(f"checkpoint not found: {args.model}")

    import evaluate_ppo as evaluator

    evaluator.BITS_PRICE = 0.1
    model = evaluator.PPO.load(str(args.model))
    rows = []
    print("Uncapped evaluation at c=0.1", flush=True)
    for name in METHODS:
        row = summarize(evaluator, name, model)
        rows.append(row)
        print(
            f"{name}: {row['successful_merges']}/{row['episodes']} merges, "
            f"{row['requests_per_episode']} requests/episode, "
            f"{row['mean_steps_to_merge']} mean steps to merge",
            flush=True,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved to {args.output}")


if __name__ == "__main__":
    main()
