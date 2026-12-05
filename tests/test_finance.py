"""Verify real debits, mineral income timing and maintenance arrears."""
from decimal import Decimal

import pandas as pd
import pytest

from city.environment import CityEnv
from city.finance import FinancialLedger
from city.simulation import Config


def step(env, ledger, **proposals):
    actions = dict.fromkeys(env.agents, 0) | proposals
    _, _, _, _, decisions = env.step(actions)
    ledger.close_quarter(env.city, decisions, env.construction_charges)


def test_charges_only_started_construction_and_books_income_on_completion(tmp_path):
    env = CityEnv(Config(years=1, budget=330))
    env.reset(seed=11)
    ledger = FinancialLedger(env.city)
    step(env, ledger, healthcare=1, economy=2)
    step(env, ledger)
    step(env, ledger)
    step(env, ledger)
    ledger.write(tmp_path)
    df = pd.read_csv(tmp_path / "financial_ledger.csv", dtype=str)
    agents = pd.read_csv(tmp_path / "agent_expenditure.csv", dtype=str)
    assert list(map(Decimal, df["industrial_income"])) == [0, 0, 6, 6]
    assert list(map(Decimal, df["construction_expenditure"])) == [330, 0, 0, 0]
    assert agents.query("quarter == '1' and agent == 'healthcare'").iloc[0]["outcome"] == "unaffordable"
    assert all(map(lambda x: Decimal(x) == 0, df["reconciliation_difference"]))
    assert len(agents) == 20
    assert (tmp_path / "financial_report.md").is_file()


def test_arrears_accumulate_then_settle():
    env = CityEnv(Config(years=1, budget=0, population=1))
    env.reset(seed=11)
    ledger = FinancialLedger(env.city)
    step(env, ledger)
    first = ledger.entries[-1]
    assert first["closing_treasury"] == first["obligations_paid"] - first["total_revenue"] == 0
    assert first["closing_arrears"] > 0
    assert first["net_income"] == -first["closing_arrears"]

    # Supply a high-population fixture on the next quarter to exercise repayment.
    env.city.population = 100
    step(env, ledger)
    last = ledger.entries[-1]
    assert last["closing_arrears"] == 0
    assert last["obligations_paid"] == last["maintenance_expense"] + first["closing_arrears"]
    assert last["closing_treasury"] == last["net_income"] - first["closing_arrears"]
    assert ledger.annual()[0]["quarters_reported"] == 2


def test_rejects_unbalanced_cash_and_agent_debits():
    env = CityEnv(Config())
    env.reset(seed=11)
    ledger = FinancialLedger(env.city)
    _, _, _, _, decisions = env.step(dict.fromkeys(env.agents, 1))
    charges = env.construction_charges.copy()
    ledger_error = dict(charges, housing=179)
    with pytest.raises(ValueError, match="incorrect construction debit"):
        ledger.close_quarter(env.city, decisions, ledger_error)
    env.city.cash += .01
    with pytest.raises(ValueError, match="failed reconciliation"):
        ledger.close_quarter(env.city, decisions, charges)
    assert not ledger.entries
