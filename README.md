<div align="center">

# bond-portfolio-optimizer

**Build and rebalance bond portfolios from plain-text rules.**

[![CI](https://github.com/Aryan-Pillai7/bond-portfolio-optimizer/actions/workflows/ci.yml/badge.svg)](https://github.com/Aryan-Pillai7/bond-portfolio-optimizer/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)
![Solvers](https://img.shields.io/badge/solvers-OSQP%20%7C%20HiGHS-555555)

[Quick start](#quick-start) · [Features](#features) · [How it works](#how-it-works) · [Guide](docs/GUIDE.md) · [Limitations](#limitations)

</div>

Write your investment rules in YAML. The library finds the bond portfolio that tracks a benchmark, or covers future payments, within those rules. Then it turns the answer into whole-lot trades you could place. If the rules contradict each other, it tells you which ones.

> [!NOTE]
> All bonds are synthetic. The 2,000-bond municipal universe, its spreads, volatilities and trading costs are illustrative, not market data. This is a study project, not investment advice.

## Quick start

Needs Python 3.11 or later.

```bash
git clone https://github.com/Aryan-Pillai7/bond-portfolio-optimizer
cd bond-portfolio-optimizer
pip install -e ".[dev]"
python examples/build_portfolio.py
```

```text
Core municipal: $500M into 376 of 2000 synthetic bonds
Tracking error  13.3 bp a year (ideal, ignoring lot sizes: 12.8 bp in 879 bonds)
Trading cost    $687k    Cash left $1.75M
Duration        9.74  (benchmark 9.73)
Yield %         3.67  (benchmark 3.76)

What is holding it back:
  Raising the maximum for rating BBB (now 5%) by 1 percentage point would cut tracking error by about 4.65 bp.
```

To change the portfolio, edit the rules, not the code:

```yaml
position: {max: 2%}
state:
  each_max: 15%
  groups:
    IL: {max: 5%}
rating:
  groups:
    BBB: {max: 5%}
```

## Features

| | |
|---|---|
| **Portfolio construction** | Minimizes tracking error under duration, sector, issuer, state and rating limits |
| **Realistic trading** | Bid-ask costs, market impact, liquidity limits, whole lots and minimum positions |
| **Rules as YAML** | Mistakes get a message saying where, such as `position > max: 5 is outside 0% to 100%` |
| **Conflict diagnosis** | Names the smallest set of rules that clash, and the smallest change that fixes it |
| **Event-driven rebalancing** | Reacts to cash flows, rating changes and price moves, and logs metrics before and after |
| **Liability matching** | Matches key-rate durations to a schedule of future payments |
| **Scenarios** | Reprices every bond under stress tests and real US Treasury moves from 2013, 2020 and 2022 |

## Results

**Whole lots cost little.** Investing $500M with [`core_muni.yaml`](guidelines/core_muni.yaml):

| | Ideal weights | Whole lots |
|---|--:|--:|
| Bonds held | 879 | 376 |
| Tracking error (bp a year) | 12.8 | 13.3 |

**The portfolio follows its target when rates move.** The 2022 rate rises, replayed on synthetic bonds:

| | Portfolio | Target | Difference |
|---|--:|--:|--:|
| Tracking a benchmark | -21.94% | -21.92% | -0.01% |
| Matching a $263M liability | -$55.5M | -$56.2M | +$0.7M |

Differences are calculated before rounding.

## Examples

| Command | Shows |
|---|---|
| `python examples/build_portfolio.py` | What to buy, and which rules cost the most |
| `python examples/find_conflicts.py` | Why a set of rules cannot be met |
| `python examples/rebalance_events.py` | The portfolio before and after each event |
| `python examples/match_pension.py` | Bonds matched to future pension payments |

The [guide](docs/GUIDE.md) walks through each one without assuming any coding.

<details>
<summary><b>Use it from Python</b></summary>

```python
from bondopt.guidelines import load_guidelines
from bondopt.rebalance import CashFlow, Market, Rebalancer, summarize
from bondopt.trading import Account
from bondopt.universe import generate_universe

bonds = generate_universe()
rules = load_guidelines("guidelines/core_muni.yaml")
engine = Rebalancer(Market(bonds), Account.from_cash(bonds, 500), rules)

engine.handle()
print(summarize(engine.handle(CashFlow(amount_musd=25))))
```

</details>

## How it works

```mermaid
flowchart LR
    Y[YAML rules] --> L[Limits]
    B[Bonds] --> R[Risk model]
    L --> O[Ideal weights<br/>OSQP]
    R --> O
    O --> T[Whole-lot trades<br/>OSQP + HiGHS]
    T --> P[Portfolio]
    E[Events] --> P
    P -- rebalance --> O
    L -. rules clash .-> D[Diagnosis]
```

These solvers cannot handle squared risk and whole lots in one problem, so trades are planned in three steps:

1. **Ideal.** OSQP finds the best weights, counting trading costs.
2. **Select.** Bonds worth a full minimum position are kept, and OSQP re-optimizes among them.
3. **Round.** HiGHS rounds to whole lots while staying close to step 2's risk, factor by factor.

This is a heuristic. It does not prove that no better whole-lot portfolio exists, but the ideal weights show how much is lost: 0.5 bp in the example above.

<details>
<summary><b>Project structure</b></summary>

```text
src/bondopt/
├── bonds.py         Prices, yields, duration, convexity, key-rate durations
├── universe.py      Synthetic municipal bonds and their benchmark
├── risk.py          Factor risk model
├── limits.py        Portfolio limits as linear constraints
├── optimizer.py     Ideal weights
├── trading.py       Costs, liquidity and whole lots
├── guidelines.py    YAML rules
├── diagnostics.py   Conflicts and the cost of each limit
├── rebalance.py     Events and the before/after log
├── liability.py     Matching future payments
└── scenarios.py     Stress tests and past Treasury moves
guidelines/          Rule files to copy and edit
examples/            Runnable scripts
docs/GUIDE.md        Guide for non-programmers
tests/
```

</details>

<details>
<summary><b>Conventions</b></summary>

- Money is in $ millions, times in years, and rates and weights are decimals (0.05 is 5%). In YAML, write weights as `5%`.
- Prices are per 100 of face value. Dirty prices include accrued interest and clean prices do not.
- Yields compound twice a year. The zero curve compounds continuously.
- Tracking error is annual, in basis points (1 bp is 0.01%).

</details>

## Testing

```bash
pytest
```

The tests compare results with hand calculations, full repricing and a second solver. They also throw random markets, rules and events at the whole system, and check that no trade breaks a limit. Every push runs them on Python 3.11 and 3.13, runs the examples and builds the package.

## Limitations

- Bonds are treated as bullets. Call options, common in long municipals, are not modelled.
- Historical scenarios apply Treasury par-yield changes to synthetic bonds as if they were zero-rate changes, with spreads unchanged. They are not a backtest.
- Volatilities and correlations are assumed, not estimated.
- Taxes and settlement timing are ignored.

## Author

**Aryan Pillai** · [GitHub](https://github.com/Aryan-Pillai7) · [LinkedIn](https://www.linkedin.com/in/aryan-pillai-941a43294)
