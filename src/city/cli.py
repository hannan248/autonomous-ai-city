"""Command-line entry points for automated experiments and playback."""
import argparse
import json
import tomllib
from datetime import datetime
from pathlib import Path

import torch

from .environment import CityEnv
from .experiment import episode, experiment, load_models, policies
from .simulation import Config


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, help="TOML file with a [city] table")
    parser.add_argument("--years", type=int)
    parser.add_argument("--threads", type=int, default=1)
    commands = parser.add_subparsers(dest="command", required=True)
    run = commands.add_parser("experiment")
    run.add_argument("--seeds", type=int, nargs="+", default=[11, 23, 37])
    run.add_argument("--episodes", type=int, default=30)
    run.add_argument("--output", type=Path)
    run.add_argument("--no-record", action="store_true")
    play = commands.add_parser("play")
    play.add_argument("--checkpoint", type=Path, required=True)
    play.add_argument("--seed", type=int, default=1000011)
    play.add_argument("--years-per-hour", type=float, default=10)
    play.add_argument("--online", action="store_true")
    play.add_argument("--learner", choices=("legacy", "masked", "commitment"), default="legacy",
                      help="Checkpoint input layout; use masked for benchmark candidate weights")
    play.add_argument("--headless", action="store_true")
    play.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    config = {}
    if args.config:
        with args.config.open("rb") as file:
            config = tomllib.load(file)["city"]
    if args.years is not None:
        config["years"] = args.years
    if args.command == "play" and not args.config:
        manifest = args.checkpoint.parents[2] / "manifest.json" if len(args.checkpoint.parents) > 2 else None
        if manifest and manifest.is_file():
            config = json.loads(manifest.read_text(encoding="utf-8"))["config"] | config
    config = Config(**config)
    identifier = datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    if args.command == "experiment":
        if args.episodes < 1 or len(set(args.seeds)) != len(args.seeds) or any(
            not 0 <= seed < 1_000_000 - args.episodes for seed in args.seeds
        ):
            parser.error("Use positive episode counts and distinct nonnegative seeds below 1M minus episodes")
        experiment(config, args.seeds, args.episodes,
                   args.output or Path("experiments") / identifier, not args.no_record)
    else:
        from math import isfinite

        if not isfinite(args.years_per_hour) or args.years_per_hour <= 0:
            parser.error("--years-per-hour must be finite and positive")
        if args.learner != "legacy":
            from .learning import CommitmentCityEnv, LearningCityEnv

            env_type = CommitmentCityEnv if args.learner == "commitment" else LearningCityEnv
            env = env_type(config)
        else:
            env = CityEnv(config)
        models = policies(env, args.seed)
        load_models(models, args.checkpoint)
        mode = "online" if args.online else "frozen"
        output = args.output or Path("experiments") / f"play-{identifier}" / f"seed-{args.seed}" / mode
        output.mkdir(parents=True, exist_ok=False)
        states, _, _, summary = episode(
            env, args.seed, mode, models, epsilon=0.10 if args.online else 0,
            output=output, visible=not args.headless, years_per_hour=args.years_per_hour,
            record=True
        )
        (output / "summary.json").write_text(json.dumps(
            dict(mode=mode, learner=args.learner, seed=args.seed, config=config.__dict__,
                 checkpoint=str(args.checkpoint),
                 final=states[-1], **summary), indent=2
        ), encoding="utf-8")
        print(f"Playback artifacts: {output}")


if __name__ == "__main__":
    main()
