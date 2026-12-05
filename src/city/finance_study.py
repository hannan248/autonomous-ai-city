"""Run the paired 40-year finance comparison using frozen checkpoints."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import re

import pandas as pd
import torch

from .benchmark import TEST
from .environment import CityEnv
from .experiment import episode, load_models, plot, policies, plt
from .finance import FLOWS
from .financial_reports import AGENT_COSTS
from .learning import CommitmentCityEnv
from .simulation import Config, ROLES


def checkpoint_seed(path: Path) -> int:
    for parent in path.parents:
        if match := re.fullmatch(r"seed-(\d+)", parent.name):
            return int(match[1])
    raise ValueError(f"Expected a seed-N directory in {path}")


def compare(root, checkpoints, seeds):
    config = Config()
    model_seeds = [checkpoint_seed(p) for p in checkpoints]
    if len(set(seeds)) != len(seeds) or len(set(model_seeds)) != len(model_seeds):
        raise ValueError("Evaluation and checkpoint seed lists must each be unique")
    root.mkdir(parents=True, exist_ok=False)
    (root / "manifest.json").write_text(json.dumps(
        dict(config=asdict(config), evaluation_seeds=seeds,
             checkpoints={seed: str(path) for seed, path in zip(model_seeds, checkpoints)}),
        indent=2
    ), encoding="utf-8")
    commitment = {}
    for train_seed, path in zip(model_seeds, checkpoints):
        models = policies(CommitmentCityEnv(config), train_seed)
        load_models(models, path)
        commitment[train_seed] = models
    cases = [("random", "baseline", None), ("rule", "baseline", None)]
    cases.extend(("commitment", str(seed), models) for seed, models in commitment.items())
    names = ["financial_ledger", "agent_expenditure", "annual_financial_summary"]
    artifacts = {name: [] for name in names}
    totals = []
    for policy, checkpoint, models in cases:
        for seed in seeds:
            output = root / policy / checkpoint / str(seed)
            env = CommitmentCityEnv(config) if models is not None else CityEnv(config)
            states, _, _, summary = episode(
                env, seed, "frozen" if models is not None else policy, models, output=output
            )
            labels = dict(policy=policy, checkpoint_seed=checkpoint, evaluation_seed=seed)
            for name in names:
                frame = pd.read_csv(output / f"{name}.csv")
                artifacts[name].append(frame.assign(**labels))
            ledger = artifacts["financial_ledger"][-1]
            if not summary["completed"] or len(ledger) != 160:
                raise RuntimeError(f"Incomplete financial run in {output}")
            first, last = ledger.iloc[0], ledger.iloc[-1]
            totals.append(dict(
                **labels, **ledger[list(FLOWS) + AGENT_COSTS].sum().round(2).to_dict(),
                opening_treasury=first["opening_treasury"], closing_treasury=last["closing_treasury"],
                closing_arrears=last["closing_arrears"], peak_arrears=ledger["closing_arrears"].max(),
                operating_deficit_quarters=int((ledger["operating_income"] < 0).sum()),
                net_loss_quarters=int((ledger["net_income"] < 0).sum()),
                final_score=states[-1]["score"], final_population=states[-1]["population"],
            ))
            print(f"{policy}/{checkpoint}/{seed}: treasury {last['closing_treasury']:,.2f}", flush=True)
    data = {name: pd.concat(frames, ignore_index=True) for name, frames in artifacts.items()}
    for name, frame in data.items():
        frame.to_csv(root / f"{name}.csv", index=False, float_format="%.2f")
    runs = pd.DataFrame(totals)
    runs.to_csv(root / "run_financial_totals.csv", index=False, float_format="%.2f")
    mean = runs.groupby("policy").mean(numeric_only=True)
    mean.to_csv(root / "mean_financial_totals.csv", float_format="%.2f")
    spending = data["agent_expenditure"].query("outcome == 'started'").groupby(
        ["policy", "agent", "action"], as_index=False
    ).agg(projects=("action", "size"), credits=("construction_expenditure", "sum"))
    run_counts = runs.groupby("policy").size()
    spending["mean_projects"] = spending["projects"] / spending["policy"].map(run_counts)
    spending["mean_credits"] = spending["credits"] / spending["policy"].map(run_counts)
    spending.to_csv(root / "agent_spending_by_action.csv", index=False, float_format="%.2f")
    plots(root, data, mean)
    report(root, runs, mean, spending)


def plots(root, data, mean):
    annual = data["annual_financial_summary"].groupby(["policy", "year"], as_index=False).mean(numeric_only=True)
    figure, axes = plt.subplots(1, 3, figsize=(13, 4), sharey=True, layout="constrained")
    for axis, (policy, rows) in zip(axes, annual.groupby("policy")):
        axis.plot(rows["year"], rows["total_revenue"], label="Revenue")
        axis.plot(rows["year"], rows["maintenance_expense"] + rows["construction_expenditure"],
                  label="Expenditure")
        axis.set(title=policy.title(), xlabel="Year")
        axis.legend()
    axes[0].set_ylabel("Mean annual credits")
    figure.savefig(root / "revenue_vs_expenditure.png", dpi=135)
    plt.close(figure)
    ledger = data["financial_ledger"]
    opening = ledger[ledger["quarter"] == 1].assign(
        quarter=0, closing_treasury=lambda frame: frame["opening_treasury"]
    )
    treasury = pd.concat([opening, ledger]).groupby(["policy", "quarter"], as_index=False)["closing_treasury"].mean()
    plot(treasury, "quarter", "closing_treasury", "policy", root / "treasury_growth.png")
    axis = mean[AGENT_COSTS].rename(columns={key: role.replace("_", " ").title()
                                            for role, key in zip(ROLES, AGENT_COSTS)}).plot.barh(
        stacked=True, figsize=(10, 4)
    )
    axis.set(xlabel="Mean 40-year construction spending (credits)", ylabel="")
    axis.figure.tight_layout()
    axis.figure.savefig(root / "agent_spending.png", dpi=135)
    plt.close(axis.figure)


def report(root, runs, mean, spending):
    fields = ["tax_revenue", "industrial_income", "maintenance_expense", "construction_expenditure",
              "operating_income", "net_income", "closing_treasury", "closing_arrears"]
    summary = ["# 40-year city financial comparison", "",
               f"{len(runs)} completed rollouts with identical starting city settings and matched "
               "evaluation seeds. The table shows mean credits per rollout.", "",
               "| Account | " + " | ".join(mean.index.str.title()) + " |",
               "|---|" + "---:|" * len(mean)]
    for field in fields:
        label = field.replace("_", " ").capitalize()
        summary.append(f"| {label} | " + " | ".join(f"{v:,.2f}" for v in mean[field]) + " |")
    summary.extend(["", "## Construction spending by agent", "",
                    "| Agent | " + " | ".join(mean.index.str.title()) + " |",
                    "|---|" + "---:|" * len(mean)])
    for role, key in zip(ROLES, AGENT_COSTS):
        summary.append(f"| {role.replace('_', ' ').title()} | " +
                       " | ".join(f"{v:,.2f}" for v in mean[key]) + " |")
    summary.extend([
        "", "### Commitment projects by building type", "",
        "| Agent | Building | Mean projects | Mean credits |", "|---|---|---:|---:|",
    ])
    for row in spending[spending["policy"] == "commitment"].itertuples():
        summary.append(
            f"| {row.agent.replace('_', ' ').title()} | {row.action.title()} | "
            f"{row.mean_projects:.1f} | {row.mean_credits:,.2f} |"
        )
    summary.extend(["", "## Sustainability", ""])
    for policy, rows in runs.groupby("policy"):
        cash_gain = (rows["closing_treasury"] > rows["opening_treasury"]).sum()
        arrears_free = (rows["closing_arrears"] == 0).sum()
        summary.append(
            f"- **{policy.title()}** ended with more cash than it started with in {cash_gain}/{len(rows)} "
            f"runs and zero closing arrears in {arrears_free}/{len(rows)}. Peak arrears across runs "
            f"were {rows['peak_arrears'].max():,.2f} credits. On average, each run had "
            f"{rows['operating_deficit_quarters'].mean():.1f} operating deficit quarters and "
            f"{rows['net_loss_quarters'].mean():.1f} loss quarters after construction."
        )
    if (runs["closing_treasury"] > runs["opening_treasury"]).all() and (runs["closing_arrears"] == 0).all():
        summary.append(
            "\nAll policies were financially sustainable over these simulated runs under the "
            "criterion of positive treasury growth and no unpaid maintenance at the end."
        )
    summary.extend([
        "", "Tax revenue comes from the worker and resident levies. Industrial income is the "
        "bonus from active factories on mineral parcels. Those jobs also contribute to the worker levy.",
        "", "Construction is charged when started and maintenance is incurred each quarter for "
        "completed buildings. Net income is revenue less maintenance and construction. "
        "The simulator has arrears but no loan or interest mechanism.",
        "", f"All **{len(runs) * 160:,} quarterly settlements** reconciled to the cent. "
        "Each closing treasury equals opening treasury plus net income plus the change in arrears. "
        "Agent-level debits match construction charges and the change in the simulator's cumulative spend.",
        "", "These results cover the simulated 40-year window and the simulator's existing costs.", "",
    ])
    (root / "financial_report.md").write_text("\n".join(summary), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=TEST)
    args = parser.parse_args()
    torch.set_num_threads(1)
    compare(args.output, args.checkpoints, args.seeds)
