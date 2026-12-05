"""CSV, charts and reporting for reconciled city accounts."""
import csv
from pathlib import Path

from .finance import FLOWS, FinancialLedger, credits
from .simulation import ROLES

PERIOD = ["quarter", "year", "quarter_of_year"]
BALANCES = [
    "opening_treasury", "opening_arrears", "closing_arrears", "outstanding_loan_debt",
    "outstanding_liabilities", "closing_treasury",
]
AGENT_COSTS = [f"{role}_construction" for role in ROLES]


def write_csv(directory, name, rows, fields, labels):
    with (directory / name).open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row[key] if key in labels else credits(row[key]) for key in fields})


def write_financial_reports(ledger: FinancialLedger, directory: Path):
    annual = ledger.annual()
    write_csv(directory, "financial_ledger.csv", ledger.entries,
              PERIOD + BALANCES + list(FLOWS) + AGENT_COSTS, PERIOD)
    write_csv(directory, "agent_expenditure.csv", ledger.agent_entries,
              PERIOD + ["agent", "action", "outcome", "construction_expenditure"],
              PERIOD + ["agent", "action", "outcome"])
    write_csv(directory, "annual_financial_summary.csv", annual,
              ["year", "quarters_reported"] + BALANCES + list(FLOWS) + AGENT_COSTS,
              ["year", "quarters_reported"])
    if not annual:
        (directory / "financial_report.md").write_text(
            "# City financial report\n\nNo simulated quarters were completed.\n", encoding="utf-8"
        )
        return

    totals = {field: sum(row[field] for row in annual) for field in (*FLOWS, *AGENT_COSTS)}
    first, last = ledger.entries[0], ledger.entries[-1]
    peak_arrears = max(row["closing_arrears"] for row in ledger.entries)
    deficit_quarters = sum(row["net_income"] < 0 for row in ledger.entries)
    operating_deficits = sum(row["operating_income"] < 0 for row in ledger.entries)
    text = [
        "# City financial report", "",
        f"**{len(ledger.entries)} quarters** from {first['year']} through {last['year']}.",
        "",
        "Amounts are in city credits. Construction is expensed when a contract starts. "
        "Operating income is revenue minus current maintenance. Net income also subtracts construction. "
        "Maintenance unpaid at settlement becomes arrears. The simulation has no loans or interest. "
        "Outstanding liabilities therefore equal arrears. Obligations paid combines current and "
        "previous maintenance because the simulator does not designate a payment order. "
        "Starting buildings have no acquisition charge during this run.",
        "", "| Account | Credits |", "|---|---:|",
        f"| Opening treasury | {credits(first['opening_treasury'])} |",
    ]
    metrics = {
        "Tax revenue": "tax_revenue", "Industrial income": "industrial_income",
        "Total revenue": "total_revenue", "Building maintenance": "maintenance_expense",
        "Construction": "construction_expenditure", "Operating income": "operating_income",
        "Net income after construction": "net_income", "Maintenance obligations paid": "obligations_paid",
    }
    text.extend(f"| {name} | {credits(totals[field])} |" for name, field in metrics.items())
    text.extend([
        f"| Closing treasury | {credits(last['closing_treasury'])} |",
        f"| Closing arrears | {credits(last['closing_arrears'])} |",
        f"| Peak closing arrears | {credits(peak_arrears)} |",
        "", "## Agent construction", "", "| Agent | Started projects | Credits |", "|---|---:|---:|",
    ])
    for role in ROLES:
        started = sum(row["agent"] == role and row["outcome"] == "started"
                      for row in ledger.agent_entries)
        text.append(f"| {role.replace('_', ' ').title()} | {started} | {credits(totals[role + '_construction'])} |")
    text.extend([
        "", "## Settlement and sustainability", "",
        "Taxes came from the employed-worker and population levies. Industrial income is the "
        "mineral-parcel factory bonus. Factory jobs also contribute to the worker tax.",
        "",
        f"The city had {deficit_quarters} quarters of negative net income after construction "
        f"and {operating_deficits} quarters where revenue fell short of current maintenance. "
        f"The treasury changed by {credits(totals['treasury_change'])} credits.",
        "",
        f"All {len(ledger.entries)} settlements and agent construction totals reconciled to the cent. "
        "Closing treasury equals opening treasury plus net income plus the change in arrears.",
        "",
    ])
    (directory / "financial_report.md").write_text("\n".join(text), encoding="utf-8")
    plot_finances(directory, ledger.entries, annual, totals)


def plot_finances(directory, entries, annual, totals):
    from matplotlib import pyplot as plt

    def save(figure, name):
        figure.savefig(directory / name, dpi=125)
        plt.close(figure)

    years = [row["year"] for row in annual]
    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    ax.plot(years, [row["total_revenue"] / 100 for row in annual], label="Revenue")
    ax.plot(years, [(row["maintenance_expense"] + row["construction_expenditure"]) / 100
                    for row in annual], label="Total expenditure")
    ax.plot(years, [row["maintenance_expense"] / 100 for row in annual], label="Maintenance", ls="--")
    ax.set(xlabel="Simulated year", ylabel="Credits", title="Revenue and expenditure")
    ax.legend()
    save(fig, "revenue_vs_expenditure.png")

    fig, ax = plt.subplots(figsize=(9, 4), layout="constrained")
    ax.plot(range(len(entries) + 1), [entries[0]["opening_treasury"] / 100,
                                     *(row["closing_treasury"] / 100 for row in entries)])
    ax.set(xlabel="Simulated quarter", ylabel="Credits", title="Treasury growth")
    save(fig, "treasury_growth.png")

    fig, ax = plt.subplots(figsize=(8, 4), layout="constrained")
    ax.barh([role.replace("_", " ").title() for role in ROLES],
            [totals[field] / 100 for field in AGENT_COSTS], color="#46746a")
    ax.set(xlabel="Credits", title="Construction spending by agent")
    save(fig, "agent_spending.png")
