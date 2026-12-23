# Matches bonds to future payments: match_pension.py [guidelines.yaml] [assets in $ millions]

import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bondopt.guidelines import GuidelineError, load_guidelines
from bondopt.liability import liability_target, match_liability
from bondopt.optimizer import InfeasibleError
from bondopt.risk import build_risk_model
from bondopt.scenarios import run_liability_scenarios
from bondopt.trading import Account
from bondopt.universe import KEY_TENORS, KRD_COLUMNS, generate_universe


def main(path, assets):
    rules = load_guidelines(path)
    if not rules.liabilities:
        sys.exit("This file has no liabilities section")
    schedule = rules.liabilities.to_schedule()
    bonds = generate_universe()
    risk = build_risk_model(bonds)
    plan = match_liability(bonds, schedule, risk, rules.to_limits(bonds), Account.from_cash(bonds, assets),
                           rules.trading.to_rules(), rules.liabilities.key_rate_band)
    w = plan.account.weights(bonds)
    _, needed = liability_target(schedule, risk, plan.account.value(bonds))

    print(f"{rules.name}: payments worth ${schedule.value():.1f}M today, assets ${assets:g}M")
    print(f"Holds {(w > 0).sum()} bonds, yielding {w @ bonds['yield'] * 100:.2f}%\n")
    print("Sensitivity to each part of the yield curve (years):")
    print("  tenor  " + "".join(f"{k:>7}y" for k in KEY_TENORS))
    print("  needed " + "".join(f"{k:8.2f}" for k in needed))
    print("  held   " + "".join(f"{k:8.2f}" for k in w @ bonds[list(KRD_COLUMNS)]))
    print("\nWhat if? Changes in $ millions (surplus is assets minus what is owed):")
    print(run_liability_scenarios(bonds, plan.account, schedule).round(2).to_string(index=False))


if __name__ == "__main__":
    try:
        main(sys.argv[1] if len(sys.argv) > 1 else ROOT / "guidelines" / "pension.yaml",
             float(sys.argv[2]) if len(sys.argv) > 2 else 280)
    except (GuidelineError, InfeasibleError, OSError, ValueError) as error:
        sys.exit(f"Error: {error}")
