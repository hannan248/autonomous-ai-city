"""Unattended duration studies with frozen, paired checkpoint evaluation."""
import argparse
import json
from dataclasses import asdict
from itertools import product
from pathlib import Path
from time import perf_counter

import pandas as pd
import torch

from .environment import CityEnv
from .experiment import episode, load_models, plot, policies, save_models
from .learning import CommitmentCityEnv, LearningCityEnv
from .simulation import Config

VALIDATION = (2_001_103, 2_002_309, 2_003_721)
TEST = (3_001_117, 3_002_339, 3_003_751)
VARIANTS = {"legacy": CityEnv, "masked": LearningCityEnv, "commitment": CommitmentCityEnv}


def write_csv(frame, path):
    temporary = path.with_suffix(".csv.tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def tables(root, evaluations, training, test_rows=None):
    frame = pd.DataFrame(evaluations)
    write_csv(frame, root / "validation.csv")
    samples = pd.DataFrame(training)
    write_csv(samples, root / "training.csv")
    if not frame.empty:
        curve = frame.groupby(["variant", "episode"], as_index=False)["score"].mean()
        plot(curve, "episode", "score", "variant", root / "validation-score.png")
    if not samples.empty:
        recent = samples.assign(series=samples["variant"] + "/" + samples["role"])
        recent = recent.groupby(["series", "episode"], as_index=False)["loss"].mean()
        plot(recent, "episode", "loss", "series", root / "training-loss.png")
    if test_rows is None:
        return
    results = pd.DataFrame(test_rows)
    write_csv(results, root / "test.csv")
    columns = ["score", "population", "budget", "reliability", "healthcare", "education",
               "employment", "satisfaction", "pollution", "resource_efficiency"]
    # Average over checkpoint seeds first; spread then describes the same city seeds per policy.
    per_city = results.groupby(["variant", "evaluation_seed"])[columns].mean().reset_index()
    aggregate = per_city.groupby("variant")[columns].agg(["mean", "std"])
    aggregate.to_csv(root / "test-summary.csv")
    paired = per_city.pivot(index="evaluation_seed", columns="variant", values="score")
    paired.to_csv(root / "paired-test-scores.csv")
    plot(per_city, "evaluation_seed", "score", "variant", root / "paired-test-score.png")
    (root / "report.md").write_text(
        "# Frozen policy comparison\n\n"
        "Every policy saw the same three unseen 40-year test cities. Checkpoint-seed results "
        "are averaged within each city before the mean and sample SD across cities. "
        "Final checkpoints were fixed by the training budget. Validation curves were monitored "
        "without selecting weights on the test seeds.\n\n"
        f"```text\n{aggregate.T.to_string(float_format=lambda v: f'{v:.3f}')}\n```\n\n"
        f"```text\n{paired.to_string(float_format=lambda v: f'{v:.3f}')}\n```\n\n"
        "Training curves and per-role losses are in validation.csv and training.csv. "
        "The masked variant bundles changes. Commitment adds a capacity-balance reward atop the masked variant.\n",
        encoding="utf-8",
    )


def evaluate(config, group, variant, train_seed, count, model=None, env_type=CityEnv, output=None):
    results = []
    for seed in group:
        mode = "frozen" if model is not None else variant
        path = output / str(seed) if output else None
        states, _, _, cost = episode(env_type(config), seed, mode, models=model, output=path)
        results.append(dict(variant=variant, train_seed=train_seed, episode=count,
                            evaluation_seed=seed, **states[-1], **cost))
    return results


def run(args):
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    config = Config()
    cohort = list(product(args.variants, args.seeds))
    models = {key: policies(VARIANTS[key[0]](config), key[1]) for key in cohort}
    counts = dict.fromkeys(cohort, 0)
    saved = counts.copy()
    training, validation = [], []
    started = perf_counter()
    deadline = started + args.hours * 3600 if args.hours else float("inf")
    (root / "manifest.json").write_text(json.dumps(
        dict(config=asdict(config), training_seeds=args.seeds, variants=args.variants,
             validation_seeds=VALIDATION, test_seeds=TEST, checkpoint_every=args.every,
             episode_cap=args.episodes, hours=args.hours, epsilon_decay_episodes=args.decay_episodes,
             environment_seed="100000 * training_seed + episode_index_from_zero",
             threads=torch.get_num_threads(),
             torch=torch.__version__, original=args.original.as_posix()), indent=2
    ), encoding="utf-8")

    def checkpoint(key):
        variant, seed = key
        count = counts[key]
        folder = root / variant / f"seed-{seed}"
        checkpoint_dir = folder / f"episode-{count:05d}"
        save_models(models[key], checkpoint_dir / "checkpoints")
        rows = evaluate(config, VALIDATION, variant, seed, count, models[key], VARIANTS[variant])
        write_csv(pd.DataFrame(rows), checkpoint_dir / "validation.csv")
        validation.extend(rows)
        tables(root, validation, training)
        saved[key] = count
        mean = sum(r["score"] for r in rows) / len(rows)
        print(f"{variant} seed {seed} episode {count}: validation score {mean:.2f}", flush=True)

    while perf_counter() < deadline and any(n < args.episodes for n in counts.values()):
        for key in cohort:
            variant, seed = key
            env = VARIANTS[variant](config)
            stop = min(counts[key] + args.every, args.episodes)
            while counts[key] < stop and perf_counter() < deadline:
                index = counts[key]
                if variant == "legacy":
                    epsilon = max(.06, 1 - index / args.decay_episodes)
                else:
                    epsilon = max(.08, .95 - .87 * index / args.decay_episodes)
                # This sequence is identical across variants and disjoint from evaluation.
                env_seed = seed * 100_000 + index
                states, rewards, losses, cost = episode(
                    env, env_seed, "training", models[key], epsilon
                )
                counts[key] += 1
                for role, reward in rewards.items():
                    training.append(dict(variant=variant, train_seed=seed, episode=counts[key],
                                         environment_seed=env_seed, epsilon=epsilon, role=role,
                                         reward=reward, score=states[-1]["score"],
                                         loss=sum(losses[role]) / len(losses[role]) if losses[role] else None,
                                         **cost))
            if counts[key] > saved[key]:
                checkpoint(key)
    if not all(counts.values()):
        print("Time budget ended before every learner completed an episode.", flush=True)
    training_seconds = perf_counter() - started
    budget_exhausted = perf_counter() >= deadline
    rows = []
    demo = []
    for variant in ("random", "rule"):
        rows.extend(evaluate(config, TEST, variant, None, 0, output=root / "test" / variant))
        demo.append((variant, variant, CityEnv, None))
    for path in sorted(args.original.glob("seed-*/checkpoints/policies.pt")):
        seed = int(path.parent.parent.name.split("-")[-1])
        agents = policies(CityEnv(config), seed)
        load_models(agents, path)
        rows.extend(evaluate(config, TEST, "original", seed, 30, agents,
                             output=root / "test" / "original" / str(seed)))
        if seed == args.seeds[0]:
            demo.append(("original", "frozen", CityEnv, agents))
    for key in cohort:
        if not counts[key]:
            continue
        variant, seed = key
        env_type = VARIANTS[variant]
        rows.extend(evaluate(config, TEST, variant, seed, counts[key], models[key],
                             env_type, root / "test" / variant / str(seed)))
        if seed == args.seeds[0]:
            demo.append((variant, "frozen", env_type, models[key]))
    tables(root, validation, training, rows)
    if args.record:
        for name, mode, env_type, agents in demo:
            episode(env_type(config), TEST[0], mode, models=agents, record=True,
                    output=root / "recordings" / name)
    (root / "completed.json").write_text(json.dumps(
        {"episodes": {f"{v}/{s}": n for (v, s), n in counts.items()},
         "recordings": args.record, "budget_exhausted": budget_exhausted,
         "training_phase_seconds": training_seconds, "total_seconds": perf_counter() - started}, indent=2
    ), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--original", type=Path, default=Path("experiments/study"))
    parser.add_argument("--variants", choices=tuple(VARIANTS), nargs="+", default=["legacy", "masked"])
    parser.add_argument("--seeds", type=int, nargs="+", default=[11, 23])
    parser.add_argument("--episodes", type=int, default=120)
    parser.add_argument("--every", type=int, default=30)
    parser.add_argument("--decay-episodes", type=int, default=90)
    parser.add_argument("--hours", type=float)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--record", action="store_true")
    args = parser.parse_args()
    if (min(args.episodes, args.every, args.decay_episodes, args.threads) < 1
            or args.episodes > 100_000 or args.hours is not None and not 0 < args.hours < float("inf")
            or len(set(args.variants)) != len(args.variants) or len(set(args.seeds)) != len(args.seeds)
            or any(not 0 <= seed < 100 or seed in (20, 30) for seed in args.seeds)):
        parser.error("Use distinct variants and training seeds, positive limits and disjoint seed ranges")
    if not list(args.original.glob("seed-*/checkpoints/policies.pt")):
        parser.error("Original checkpoint directory must contain seed checkpoints")
    torch.set_num_threads(args.threads)
    run(args)


if __name__ == "__main__":
    main()
