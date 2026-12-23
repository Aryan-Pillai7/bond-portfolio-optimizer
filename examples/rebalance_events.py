# Rebalances after each event in a file: rebalance_events.py [events.yaml] [log.jsonl]

import sys
from pathlib import Path

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT / "src"))

from bondopt.guidelines import load_guidelines
from bondopt.rebalance import EventError, Market, Rebalancer, load_events, summarize
from bondopt.trading import Account
from bondopt.universe import generate_universe


def main(events_path, log_path):
    events = load_events(events_path)
    bonds = generate_universe()
    engine = Rebalancer(Market(bonds), Account.from_cash(bonds, 500),
                        load_guidelines(ROOT / "guidelines" / "core_muni.yaml"), log_path)
    for event in [None, *events]:
        print(summarize(engine.handle(event)), end="\n\n")
    if log_path:
        print(f"Logged to {log_path}")


if __name__ == "__main__":
    try:
        main(sys.argv[1] if len(sys.argv) > 1 else ROOT / "examples" / "events.yaml",
             sys.argv[2] if len(sys.argv) > 2 else None)
    except (EventError, OSError, ValueError) as error:
        sys.exit(f"Error: {error}")
