# Checks whether guidelines can be met: find_conflicts.py [guidelines.yaml]

import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bondopt.diagnostics import diagnose
from bondopt.guidelines import GuidelineError, load_guidelines
from bondopt.universe import generate_universe, market_value_benchmark

if __name__ == "__main__":
    path = sys.argv[1] if len(sys.argv) > 1 else ROOT / "guidelines" / "impossible.yaml"
    try:
        rules = load_guidelines(path)
        bonds = generate_universe()
        print(f"{rules.name}\n{diagnose(bonds, rules.to_limits(bonds), market_value_benchmark(bonds))}")
    except (GuidelineError, OSError, ValueError) as error:
        sys.exit(f"Error: {error}")
