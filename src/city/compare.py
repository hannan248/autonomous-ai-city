"""Combine duration-study artifacts and audit paired-test infrastructure choices."""
import argparse
from pathlib import Path

import pandas as pd

from .audit import shortages
from .benchmark import tables
from .environment import CityEnv
from .experiment import plt
from .simulation import ROLES


def shortage_rows(root, variant):
    for file in sorted((root / "test" / variant).rglob("decisions.csv")):
        city_seed = int(file.parent.name)
        policy_seed = int(file.parent.parent.name) if variant not in {"random", "rule"} else None
        env = CityEnv()
        env.reset(seed=city_seed)
        logs = pd.read_csv(file)
        for quarter, decisions in logs.groupby("quarter", sort=True):
            kinds = dict(zip(decisions["role"], decisions["action"]))
            options = shortages(env.city)
            yield dict(variant=variant, evaluation_seed=city_seed, policy_seed=policy_seed,
                       quarter=quarter, eligible=bool(options), feasible_shortages=" ".join(options),
                       waited=kinds["infrastructure"] == "wait")
            actions = {role: 0 if kind == "wait" else ROLES[role].index(kind) + 1
                       for role, kind in kinds.items()}
            env.step(actions)


def combine(roots, output):
    output.mkdir(parents=True, exist_ok=False)
    evaluations, training, test = [], [], []
    audited = []
    seen = set()
    for root in roots:
        validation = pd.read_csv(root / "validation.csv")
        scores = pd.read_csv(root / "test.csv")
        rows = pd.read_csv(root / "training.csv")
        if not seen:
            expected_seeds = set(scores["evaluation_seed"])
        if set(scores["evaluation_seed"]) != expected_seeds:
            raise ValueError("Test seeds differ across studies")
        for variant, group in scores.groupby("variant"):
            if variant in seen:
                continue
            test.extend(group.to_dict("records"))
            training.extend(rows[rows["variant"] == variant].to_dict("records"))
            evaluations.extend(validation[validation["variant"] == variant].to_dict("records"))
            audited.extend(shortage_rows(root, variant))
            seen.add(variant)
    tables(output, evaluations, training, test)
    rows = pd.DataFrame(audited)
    rows.to_csv(output / "infrastructure-shortages.csv", index=False)
    summary = rows[rows["eligible"]].groupby("variant")["waited"].agg(
        opportunities="size", waits="sum", rate="mean"
    ).reindex(sorted(seen))
    summary[["opportunities", "waits"]] = summary[["opportunities", "waits"]].fillna(0).astype(int)
    summary.to_csv(output / "infrastructure-summary.csv")
    figure, axis = plt.subplots(figsize=(9, 4), layout="constrained")
    labels = [f"{name}\n(n={row.opportunities})" for name, row in summary.iterrows()]
    axis.bar(labels, summary["rate"].fillna(0), color="#4d8070")
    axis.set(ylabel="Wait fraction among eligible quarters", ylim=(0, 1.08))
    for i, (_, row) in enumerate(summary.iterrows()):
        note = f"{row.rate:.0%}" if row.opportunities else "N/A"
        axis.text(i, (row.rate if row.opportunities else 0) + .025, note, ha="center")
    figure.savefig(output / "infrastructure-wait.png", dpi=130)
    plt.close(figure)
    by_seed = pd.DataFrame(test).groupby(["variant", "train_seed"], dropna=False)["score"].agg(
        ["mean", "min", "max"]
    )
    by_seed.to_csv(output / "policy-seed-summary.csv")
    with (output / "report.md").open("a", encoding="utf-8") as report:
        report.write(
            "\n## Infrastructure Wait under funded shortages\n\n"
            "Coverage below 75% after pending capacity, with budget and land for a relevant "
            "project. Counts sum over test cities and available policy seeds. A missing rate "
            "indicates zero eligible quarters.\n\n"
            f"```text\n{summary.to_string(float_format=lambda value: f'{value:.3f}')}\n```\n\n"
            f"## Final score by policy seed\n\n```text\n{by_seed.to_string(float_format=lambda value: f'{value:.3f}')}\n```\n"
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("studies", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    combine(args.studies, args.output)
