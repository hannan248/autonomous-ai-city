"""Reproducible training, paired evaluation, and visual playback."""
import json
import platform
from contextlib import nullcontext
from dataclasses import asdict
from pathlib import Path
from random import Random
from time import perf_counter

import matplotlib
import pandas as pd
import psutil
import torch

from .agents import DQN
from .baselines import baseline
from .environment import CityEnv

matplotlib.use("Agg")
from matplotlib import pyplot as plt  # noqa: E402


def policies(env, seed):
    from .learning import LearningCityEnv
    from .masked_dqn import MaskedDQN

    model = MaskedDQN if isinstance(env, LearningCityEnv) else DQN
    return {role: model(env.observation_size, env.action_count(role),
                      seed + index) for index, role in enumerate(env.possible_agents)}


def save_models(models, folder):
    folder.mkdir(parents=True, exist_ok=True)
    temporary = folder / "policies.tmp"
    torch.save({role: model.network.state_dict() for role, model in models.items()}, temporary)
    temporary.replace(folder / "policies.pt")


def load_models(models, path):
    weights = torch.load(path, map_location="cpu", weights_only=True)
    for role, model in models.items():
        model.network.load_state_dict(weights[role])
        model.target.load_state_dict(weights[role])
        model.network.eval()


def episode(env, seed, mode, models=None, epsilon=0, output=None, visible=False, years_per_hour=10,
            record=False):
    """Run one policy condition and collect per-quarter state and decisions."""
    process = psutil.Process()
    cpu = sum(process.cpu_times()[:2])
    started = perf_counter()
    peak_rss = process.memory_info().rss
    obs, _ = env.reset(seed=seed)
    rng = Random(seed)
    states = [dict(quarter=0, **env.city.metrics())]
    decisions = []
    ledger = None
    if output is not None:
        from .finance import FinancialLedger

        ledger = FinancialLedger(env.city)
    losses = {role: [] for role in env.agents}
    rewards_total = dict.fromkeys(env.agents, 0.0)
    renderer = None
    if record or visible:
        import pygame as pg

        from .visualization import View

        renderer = View(visible) if visible else None
        capture = View() if record else None
        infos = {}
    if record:
        from .recording import Recording

        context = Recording(output)
    else:
        context = nullcontext()
    try:
        with context as recorder:
            if renderer:
                renderer.draw(env.city, infos, mode=mode)
            if recorder:
                recorder.quarter(capture, env.city, infos, mode)
            paused = False
            interval = 900 / years_per_hour
            deadline = perf_counter() + interval
            clock = pg.time.Clock() if visible else None
            masked = models is not None and hasattr(env, "action_masks")
            while env.agents:
                if visible:
                    quit_requested = False
                    for event in pg.event.get():
                        if event.type == pg.QUIT or (event.type == pg.KEYDOWN and event.key == pg.K_ESCAPE):
                            quit_requested = True
                        if event.type == pg.KEYDOWN and event.key == pg.K_SPACE:
                            paused = not paused
                            deadline = perf_counter() + interval
                        renderer.control(event)
                    if quit_requested:
                        break
                    if paused or perf_counter() < deadline:
                        renderer.draw(env.city, infos, paused, mode)
                        clock.tick(24)
                        continue
                    deadline = perf_counter() + interval
                if masked:
                    masks = env.action_masks()
                    actions = {r: models[r].act(obs[r], epsilon, masks[r]) for r in env.agents}
                elif models is not None:
                    actions = {r: models[r].act(obs[r], epsilon) for r in env.agents}
                else:
                    actions = baseline(env, mode, rng)
                next_obs, rewards, done, _, infos = env.step(actions)
                next_masks = env.action_masks() if masked else None
                quarter = env.city.quarter
                if ledger is not None:
                    ledger.close_quarter(env.city, infos, env.construction_charges)
                for role, reward in rewards.items():
                    rewards_total[role] += reward
                    if mode in {"training", "online"}:
                        transition = (obs[role], actions[role], reward, next_obs[role], done[role])
                        if next_masks is not None:
                            transition = (*transition, next_masks[role])
                        loss = models[role].learn(transition)
                        if loss is not None:
                            losses[role].append(loss)
                    if output:
                        decisions.append(dict(quarter=quarter, role=role, reward=reward, **infos[role]))
                obs = next_obs
                states.append(dict(quarter=quarter, **env.city.metrics()))
                peak_rss = max(peak_rss, process.memory_info().rss)
                if renderer:
                    renderer.draw(env.city, infos, mode=mode)
                if recorder:
                    recorder.quarter(capture, env.city, infos, mode, final=not env.agents)
                if mode == "online" and output and quarter % 20 == 0:
                    save_models(models, output / "checkpoints")
        if record:
            capture.save(output / "screenshots" / "final.png")
    finally:
        if visible:
            pg.display.quit()
    summary = dict(wall_seconds=perf_counter() - started,
                   cpu_seconds=sum(process.cpu_times()[:2]) - cpu,
                   peak_sampled_rss_mib=peak_rss / 1024**2,
                   completed=not env.agents)
    if output:
        output.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(states).to_csv(output / "city.csv", index=False)
        pd.DataFrame(decisions, columns=["quarter", "role", "reward", "action", "outcome"]).to_csv(
            output / "decisions.csv", index=False
        )
        ledger.write(output)
        if mode == "online":
            save_models(models, output / "checkpoints")
    return states, rewards_total, losses, summary


def train(config, seed, episodes, folder):
    env = CityEnv(config)
    models = policies(env, seed)
    rows = []
    try:
        from torch.utils.tensorboard import SummaryWriter
    except ImportError as error:
        print(f"TensorBoard unavailable; using training CSV: {error}", flush=True)
        writer_context = nullcontext()
    else:
        writer_context = SummaryWriter(str(folder / "tensorboard"))
    with writer_context as writer:
        for index in range(episodes):
            epsilon = max(0.06, 1 - index / max(1, episodes * 0.75))
            trajectory, rewards, losses, cost = episode(
                env, seed + index, "training", models, epsilon
            )
            for role, reward in rewards.items():
                mean_loss = sum(losses[role]) / len(losses[role]) if losses[role] else float("nan")
                if writer is not None:
                    writer.add_scalar(f"reward/{role}", reward, index)
                    if losses[role]:
                        writer.add_scalar(f"loss/{role}", mean_loss, index)
                rows.append(dict(episode=index + 1, environment_seed=seed + index, role=role,
                                 reward=reward, loss=mean_loss, epsilon=epsilon,
                                 score=trajectory[-1]["score"], **cost))
            if (index + 1) % 10 == 0 or index + 1 == episodes:
                save_models(models, folder / "checkpoints")
                pd.DataFrame(rows).to_csv(folder / "training.csv", index=False)
                print(f"Training seed {seed}: {index + 1}/{episodes}", flush=True)
    frame = pd.DataFrame(rows)
    plot(frame, "episode", "reward", "role", folder / "reward.png")
    return models


def plot(frame, x, y, group, path):
    fig, axis = plt.subplots(figsize=(9, 4), layout="constrained")
    for label, data in frame.groupby(group, sort=False):
        axis.plot(data[x], data[y], label=str(label))
    axis.set(xlabel=x.replace("_", " ").title(), ylabel=y.replace("_", " ").title())
    axis.grid(alpha=0.25)
    axis.legend()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def experiment(config, seeds, episodes, root: Path, record):
    """Train one population per seed and compare three policies on paired held-out runs."""
    root.mkdir(parents=True, exist_ok=False)
    (root / "manifest.json").write_text(json.dumps(
        dict(config=asdict(config), seeds=seeds, episodes=episodes, torch=torch.__version__,
             python=platform.python_version(), platform=platform.platform(),
             torch_threads=torch.get_num_threads(), recording=record), indent=2
    ), encoding="utf-8")
    results, curves = [], []
    for seed in seeds:
        folder = root / f"seed-{seed}"
        models = train(config, seed, episodes, folder)
        held_out = 1_000_000 + seed
        for mode in ("random", "rule", "frozen"):
            output = folder / mode
            states, _, _, cost = episode(
                CityEnv(config), held_out, mode, models if mode == "frozen" else None,
                output=output, record=record and mode == "frozen"
            )
            results.append(dict(seed=seed, evaluation_seed=held_out, mode=mode,
                                population_growth=states[-1]["population"] - states[0]["population"],
                                **states[-1], **cost))
            curves.extend(dict(seed=seed, mode=mode, **state) for state in states)
            print(f"Evaluation seed {held_out} {mode}: score {states[-1]['score']:.2f}", flush=True)
            if record and mode == "frozen":
                from .visualization import SIZE, pg

                comparison = pg.Surface((SIZE[0] * 2, SIZE[1]))
                for index, name in enumerate(("quarter-0000.png", "final.png")):
                    image = pg.image.load(str(output / "screenshots" / name))
                    comparison.blit(image, (index * SIZE[0], 0))
                pg.image.save(comparison, str(output / "before-after.png"))
    metrics = ["score", "population", "population_growth", "budget", "finance", "satisfaction",
               "healthcare", "education", "reliability", "unemployment", "resource_efficiency",
               "pollution", "wall_seconds", "cpu_seconds", "peak_sampled_rss_mib"]
    result_frame = pd.DataFrame(results)
    result_frame.to_csv(root / "evaluation.csv", index=False)
    aggregate = result_frame.groupby("mode")[metrics].agg(["mean", "std"])
    aggregate.to_csv(root / "summary.csv")
    trajectories = pd.DataFrame(curves)
    mean = trajectories.groupby(["mode", "quarter"], as_index=False).mean(numeric_only=True)
    for metric in ("population", "budget", "score", "construction_spend"):
        plot(mean, "quarter", metric, "mode", root / f"{metric}.png")
    paired = result_frame.pivot(index="seed", columns="mode", values="score")
    differences = paired[["frozen"]].join(paired[["random", "rule"]])
    for mode in ("random", "rule"):
        differences[f"frozen_minus_{mode}"] = differences["frozen"] - differences[mode]
    differences.to_csv(root / "paired-scores.csv")
    training = pd.concat(pd.read_csv(root / f"seed-{seed}" / "training.csv") for seed in seeds)
    cost_rows = pd.concat(
        pd.read_csv(root / f"seed-{seed}" / "training.csv").drop_duplicates("episode")
        for seed in seeds
    )
    stability = training.groupby("role")[["reward", "loss"]].agg(["mean", "std"])
    (root / "report.md").write_text(
        "# City evolution experiment\n\n"
        f"{len(seeds)} paired held-out evaluations over {config.years} simulated years. "
        f"Each seed used {episodes} training episodes. Values are mean and sample SD.\n\n"
        "Evaluation wall and CPU times for frozen runs include video encoding when enabled. "
        "RSS is sampled process memory.\n\n"
        f"Training episode time totaled {cost_rows['wall_seconds'].sum():.2f} wall seconds and "
        f"{cost_rows['cpu_seconds'].sum():.2f} CPU seconds. Peak sampled training RSS was "
        f"{cost_rows['peak_sampled_rss_mib'].max():.1f} MiB.\n\n"
        "## Final outcomes\n\n"
        f"```text\n{aggregate.T.to_string(float_format=lambda x: f'{x:.3f}')}\n```\n\n"
        "## Paired score differences\n\n"
        f"```text\n{differences.to_string(float_format=lambda x: f'{x:.3f}')}\n```\n\n"
        "## Training reward and loss across episodes\n\n"
        f"```text\n{stability.to_string(float_format=lambda x: f'{x:.4f}')}\n```\n",
        encoding="utf-8"
    )
