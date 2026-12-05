"""Replay the original decision logs to audit funding, shortages and policy values."""
import argparse
from copy import deepcopy
from pathlib import Path

import pandas as pd
import torch

from .environment import CityEnv
from .experiment import load_models, policies
from .simulation import BUILDINGS, ROLES

INFRA = {"road": "congestion", "power": "electricity", "water": "water"}


def shortages(city):
    """Flag service coverage below 75% after pending capacity is counted."""
    metrics = city.metrics()
    demand = max(1, metrics["population"])
    deficit = []
    for kind, metric in INFRA.items():
        coverage = 1 - metrics[metric] if kind == "road" else metrics[metric]
        queued = BUILDINGS[kind].capacity * sum(k == kind for k, _ in city.projects.values())
        if (coverage + queued / demand < .75 and city.cash >= BUILDINGS[kind].cost
                and city.site(kind) is not None):
            deficit.append(kind)
    return deficit


def continuation(env, actions, first_action, horizon=8):
    env = deepcopy(env)
    role = "infrastructure"
    discounted = 0
    outcome = ""
    for i in range(horizon):
        if not env.agents:
            break
        proposals = (actions | {role: first_action}) if i == 0 else dict.fromkeys(env.agents, 0)
        _, rewards, _, _, infos = env.step(proposals)
        discounted += .98 ** i * rewards[role]
        if i == 0:
            outcome = infos[role]["outcome"]
    return discounted, outcome


def audit(source, output):
    output.mkdir(parents=True, exist_ok=False)
    rows = []
    for folder in sorted(source.glob("seed-*")):
        seed = int(folder.name.split("-")[-1])
        env = CityEnv()
        agents = policies(env, seed)
        load_models(agents, folder / "checkpoints" / "policies.pt")
        for mode in ("frozen", "rule", "random"):
            obs, _ = env.reset(seed=1_000_000 + seed)
            decisions = pd.read_csv(folder / mode / "decisions.csv")
            for quarter, inputs in decisions.groupby("quarter", sort=True):
                actions = {row.role: 0 if row.action == "wait" else ROLES[row.role].index(row.action) + 1
                           for row in inputs.itertuples()}
                severe = shortages(env.city)
                m = env.city.metrics()
                row = dict(mode=mode, seed=seed, quarter=quarter,
                           budget=m["budget"], electricity=m["electricity"],
                           water=m["water"], road_coverage=1 - m["congestion"],
                           shortage=" ".join(severe), eligible=bool(severe),
                           waited=actions["infrastructure"] == 0,
                           wait_q_margin=float("nan"), best_build_return_gain_8q=float("nan"))
                if mode == "frozen" and severe:
                    obs_infra = obs["infrastructure"]
                    with torch.no_grad():
                        values = agents["infrastructure"].network(torch.from_numpy(obs_infra)).tolist()
                    if int(max(range(len(values)), key=values.__getitem__)) != actions["infrastructure"]:
                        raise RuntimeError("Checkpoint did not reproduce the recorded infrastructure action")
                    indices = [ROLES["infrastructure"].index(k) + 1 for k in severe]
                    row["wait_q_margin"] = values[0] - max(values[i] for i in indices)
                    if row["waited"]:
                        wait, _ = continuation(env, actions, 0)
                        alternatives = [continuation(env, actions, index) for index in indices]
                        started = [value - wait for value, outcome in alternatives if outcome == "started"]
                        if started:
                            row["best_build_return_gain_8q"] = max(started)
                rows.append(row)
                obs, _, _, _, _ = env.step(actions)
    table = pd.DataFrame(rows)
    table.to_csv(output / "quarter-audit.csv", index=False)
    eligible = table[table["eligible"]]
    summary = eligible.groupby("mode")["waited"].agg(opportunities="size", waits="sum", rate="mean")
    summary.to_csv(output / "shortage-waits.csv")
    counter = eligible["best_build_return_gain_8q"].dropna()
    (output / "audit.md").write_text(
        "# Original infrastructure audit\n\n"
        "Severe means less than 75% coverage after pending capacity, with funds and a free parcel. "
        "Affordability is measured before simultaneous bids. Road coverage uses one minus congestion.\n\n"
        f"```text\n{summary.to_string()}\n```\n\n"
        f"Of {len(counter)} frozen Wait quarters with a funded build that actually started under "
        f"the recorded competing bids, {(counter > 0).sum()} had a positive eight-quarter "
        f"legacy return advantage. Mean best-build advantage was {counter.mean():.3f}. "
        "This diagnostic holds other first-quarter bids fixed and sets all later bids to Wait. "
        "It does not estimate the causal benefit under the deployed continuation policy.\n",
        encoding="utf-8",
    )
    print(summary.to_string(), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("experiments/study"))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    audit(args.source, args.output)
