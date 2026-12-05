"""Quarter-by-quarter financial accounting for the existing cash model."""
from pathlib import Path

from .simulation import BUILDINGS, ROLES, City


def cents(amount: float) -> int:
    return round(amount * 100)


def credits(amount: int) -> str:
    sign = "-" if amount < 0 else ""
    whole, fraction = divmod(abs(amount), 100)
    return f"{sign}{whole}.{fraction:02d}"


FLOWS = (
    "tax_revenue", "industrial_income", "total_revenue", "construction_expenditure",
    "maintenance_expense", "operating_income", "net_income", "obligations_paid",
    "arrears_change", "treasury_change", "reconciliation_difference",
)


class FinancialLedger:
    """Capture actual cash debits and reconcile settlement in integer cents."""

    def __init__(self, city: City):
        self.start_year = city.config.start_year
        self.opening = cents(city.cash)
        self.arrears = cents(city.arrears)
        self.construction_to_date = cents(city.spent)
        self.entries: list[dict] = []
        self.agent_entries: list[dict] = []

    def close_quarter(self, city: City, decisions: dict, charges: dict) -> None:
        quarter = city.quarter
        if quarter != len(self.entries) + 1 or set(decisions) != set(ROLES) or set(charges) != set(ROLES):
            raise ValueError("Ledger requires consecutive quarters and one transaction per role")
        year, period = divmod(quarter - 1, 4)
        date = dict(quarter=quarter, year=self.start_year + year, quarter_of_year=period + 1)
        agents = []
        for role in ROLES:
            info = decisions[role]
            charge = cents(charges[role])
            expected = cents(BUILDINGS[info["action"]].cost) if info["outcome"] == "started" else 0
            if charge != expected:
                raise ValueError(f"Quarter {quarter}: incorrect construction debit for {role}")
            agents.append(dict(date, agent=role, action=info["action"], outcome=info["outcome"],
                               construction_expenditure=charge))
        construction = sum(row["construction_expenditure"] for row in agents)
        cumulative = cents(city.spent)
        if construction != cumulative - self.construction_to_date or construction > self.opening:
            raise ValueError(f"Quarter {quarter}: construction does not match city accounts")
        industrial = cents(city.industrial_income)
        revenue = cents(city.revenue)
        maintenance = cents(city.upkeep)
        closing, arrears = cents(city.cash), cents(city.arrears)
        operating = revenue - maintenance
        net = operating - construction
        # Settlement treats all maintenance obligations as a single balance.
        paid = self.arrears + maintenance - arrears
        arrears_change = arrears - self.arrears
        difference = closing - (self.opening + net + arrears_change)
        if (difference or not 0 <= paid <= self.arrears + maintenance or not 0 <= industrial <= revenue
                or min(closing, arrears, maintenance) < 0 or (closing > 0 and arrears > 0)):
            raise ValueError(f"Quarter {quarter}: treasury or arrears failed reconciliation")
        entry = dict(
            date, opening_treasury=self.opening, opening_arrears=self.arrears,
            tax_revenue=revenue - industrial, industrial_income=industrial, total_revenue=revenue,
            construction_expenditure=construction, maintenance_expense=maintenance,
            operating_income=operating, net_income=net, obligations_paid=paid,
            arrears_change=arrears_change, closing_arrears=arrears, outstanding_loan_debt=0,
            outstanding_liabilities=arrears, closing_treasury=closing,
            treasury_change=closing - self.opening, reconciliation_difference=difference,
        )
        entry.update({f"{row['agent']}_construction": row["construction_expenditure"] for row in agents})
        self.entries.append(entry)
        self.agent_entries.extend(agents)
        self.opening, self.arrears, self.construction_to_date = closing, arrears, cumulative

    def annual(self) -> list[dict]:
        years = []
        for start in range(0, len(self.entries), 4):
            quarters = self.entries[start:start + 4]
            first, last = quarters[0], quarters[-1]
            years.append(dict(
                year=first["year"], quarters_reported=len(quarters),
                opening_treasury=first["opening_treasury"], opening_arrears=first["opening_arrears"],
                **{key: sum(row[key] for row in quarters) for key in FLOWS},
                closing_treasury=last["closing_treasury"], closing_arrears=last["closing_arrears"],
                outstanding_loan_debt=last["outstanding_loan_debt"],
                outstanding_liabilities=last["outstanding_liabilities"],
                **{f"{role}_construction": sum(row[f"{role}_construction"] for row in quarters)
                   for role in ROLES},
            ))
        return years

    def write(self, directory: Path) -> None:
        from .financial_reports import write_financial_reports

        write_financial_reports(self, directory)
