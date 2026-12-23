# Builds a portfolio from cash: build_portfolio.py [guidelines.yaml] [cash in $ millions]

import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bondopt.diagnostics import explain_binding
from bondopt.guidelines import GuidelineError, load_guidelines
from bondopt.optimizer import InfeasibleError
from bondopt.risk import build_risk_model
from bondopt.scenarios import run_scenarios
from bondopt.trading import Account, plan_trades
from bondopt.universe import generate_universe, market_value_benchmark


def main(path, cash):
    bonds = generate_universe()
    benchmark = market_value_benchmark(bonds)
    risk = build_risk_model(bonds)
    rules = load_guidelines(path)
    if rules.liabilities:
        sys.exit("This file has liabilities: use examples/match_pension.py")
    plan = plan_trades(bonds, benchmark, risk, rules.to_limits(bonds), Account.from_cash(bonds, cash),
                       rules.trading.to_rules())
    w = plan.account.weights(bonds)

    print(f"{rules.name}: ${cash:g}M into {(w > 0).sum()} of {len(bonds)} synthetic bonds")
    print(f"Tracking error  {plan.tracking_error * 1e4:.1f} bp a year "
          f"(ideal, ignoring lot sizes: {plan.ideal.tracking_error * 1e4:.1f} bp in {len(plan.ideal.holdings)} bonds)")
    print(f"Trading cost    ${plan.cost * 1000:,.0f}k    Cash left ${plan.account.cash:.2f}M")
    for label, column, scale in [("Duration", "duration", 1), ("Yield %", "yield", 100)]:
        print(f"{label:15} {w @ bonds[column] * scale:.2f}  (benchmark {benchmark @ bonds[column] * scale:.2f})")

    print("\nWhat is holding it back:")
    for line in explain_binding(plan.ideal, top=5):
        print(f"  {line}")

    print("\nLargest holdings:")
    top = w.sort_values(ascending=False).head(5)
    print(bonds.loc[top.index, ["issuer", "state", "sector", "rating", "coupon", "maturity"]]
          .assign(par_musd=plan.account.par[top.index], weight=(top * 100).map("{:.2f}%".format)).to_string())

    print("\nWhat if? Returns in %:")
    print(run_scenarios(bonds, w, benchmark).round(2).to_string(index=False))


if __name__ == "__main__":
    try:
        main(sys.argv[1] if len(sys.argv) > 1 else ROOT / "guidelines" / "core_muni.yaml",
             float(sys.argv[2]) if len(sys.argv) > 2 else 500)
    except (GuidelineError, InfeasibleError, OSError, ValueError) as error:
        sys.exit(f"Error: {error}")
