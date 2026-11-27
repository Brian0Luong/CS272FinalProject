import argparse
import csv
from pathlib import Path
from statistics import mean

import numpy as np


SCENARIOS = (
    "coop_easy", "coop_front", "coop_rear", "lead_braking", "mixed",
    "truck_occlusion",
)
SEEDS = range(11, 61)
MODELS = {
    0.0: "cost_runs/cost_0/request_policy_smoke.zip",
    0.1: "request_policy_smoke.zip",
    1.0: "cost_runs/cost_1/request_policy_smoke.zip",
}
MAX_REPLY_BITS = (0, 2, 2, 512, 512)


def evaluate_episode(env, scenario, seed, cap, price, model=None):
    env.sim.scenario_choice = scenario
    obs, _ = env.reset(seed=seed)
    rng = np.random.default_rng(seed)
    bits = requests = blocked = steps = 0
    net_reward = 0.0

    while True:
        if model is None:
            proposed = int(rng.integers(0, len(MAX_REPLY_BITS)))
        else:
            action, _ = model.predict(obs, deterministic=True)
            proposed = int(np.asarray(action).item())
        if not 0 <= proposed < len(MAX_REPLY_BITS):
            raise ValueError(f"Unexpected request action: {proposed}")

        if MAX_REPLY_BITS[proposed] > cap - bits:
            action = 0
            blocked += 1
        else:
            action = proposed

        obs, reward, terminated, truncated, info = env.step(action)
        sent_bits = int(info["communication_bits"])
        if not 0 <= sent_bits <= MAX_REPLY_BITS[action]:
            raise RuntimeError(
                f"Reply size {sent_bits} does not match the cap evaluator's "
                f"cost table for action {action}. Check environment.py."
            )
        bits += sent_bits
        if bits > cap:
            raise RuntimeError(f"Episode exceeded cap: {bits} > {cap}.")
        requests += int(action != 0)
        steps += 1
        net_reward += float(reward)
        if terminated or truncated:
            return {
                "policy": "ppo" if model is not None else "random",
                "scenario": scenario,
                "seed": seed,
                "price": price,
                "cap_bits": cap,
                "success": int(info["success"]),
                "collision": int(info["collision"]),
                "bits": bits,
                "requests": requests,
                "blocked_requests": blocked,
                "steps": steps,
                "net_reward": net_reward,
            }


def print_summary(label, rows):
    merges = 100 * mean(row["success"] for row in rows)
    collisions = 100 * mean(row["collision"] for row in rows)
    bits = mean(row["bits"] for row in rows)
    peak = max(row["bits"] for row in rows)
    asks = mean(row["requests"] for row in rows)
    blocks = mean(row["blocked_requests"] for row in rows)
    reward = mean(row["net_reward"] for row in rows)
    successful_steps = [row["steps"] for row in rows if row["success"]]
    steps = f"{mean(successful_steps):.2f}" if successful_steps else "n/a"
    print(f"{label:8s} {merges:6.1f}% {collisions:8.1f}% {bits:9.1f} {peak:8d} "
          f"{asks:8.2f} {blocks:10.2f} {reward:11.3f} {steps:11s}")
    return merges, bits


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cap", type=int, default=512, help="Maximum reply bits per episode.")
    parser.add_argument("--cost", type=float, choices=MODELS, default=0.1,
                        help="Communication price and corresponding PPO checkpoint.")
    parser.add_argument("--model", help="Optional PPO checkpoint path override.")
    parser.add_argument("--output", type=Path, help="Per-episode CSV path.")
    args = parser.parse_args()
    if args.cap < 0:
        parser.error("--cap must be nonnegative")
    output = args.output or Path(f"results/eval_equal_cap_{args.cap}_cost_{args.cost:g}.csv")
    if output.exists():
        parser.error(f"Output already exists: {output}. Choose a new --output path.")

    from stable_baselines3 import PPO
    from agent import RequestEnv
    from mpc_planner import planner

    model_path = args.model or MODELS[args.cost]
    print(f"Equal cap: {args.cap} bits/episode | Price: {args.cost:g} | PPO: {model_path}",
          flush=True)
    model = PPO.load(model_path, device="cpu")
    env = RequestEnv(planner=planner, bits_price=args.cost, render_mode=None)
    results = {"ppo": [], "random": []}
    try:
        for scenario in SCENARIOS:
            for seed in SEEDS:
                for label, policy in (("ppo", model), ("random", None)):
                    results[label].append(
                        evaluate_episode(env, scenario, seed, args.cap, args.cost, policy)
                    )
            print(f"Finished {scenario}", flush=True)
    finally:
        env.close()

    print(f"\nResults on {len(results['ppo'])} identical scenario–seed pairs")
    print("Policy      Merge Collision   Bits/ep Max bits  Asks/ep Blocked/ep  Net reward Merge steps")
    ppo_success, ppo_bits = print_summary("PPO", results["ppo"])
    random_success, random_bits = print_summary("Random", results["random"])
    print(f"PPO minus random: {ppo_success - random_success:+.1f} percentage points, "
          f"{ppo_bits - random_bits:+.1f} bits/episode.")
    print("Both policies had the same cap; average actual usage may differ.")

    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("x", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(results["ppo"][0]))
        writer.writeheader()
        for rows in results.values():
            writer.writerows(rows)
    print(f"Saved per-episode results to {output}")


if __name__ == "__main__":
    main()
