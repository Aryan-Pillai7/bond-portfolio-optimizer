# bond-portfolio-optimizer

A Python library for constructing and rebalancing fixed-income portfolios. It builds bond portfolios that track a benchmark, or match future liabilities, while respecting investment guidelines, transaction costs, liquidity limits and lot sizes.

> **All bonds are synthetic.** The 2,000-bond municipal universe, its spreads, volatilities and trading costs are illustrative, not market data. This is a study project, not investment advice.

## What it does

- **Portfolio construction:** minimizes tracking error under duration, sector, issuer, state and rating limits.
- **Trading costs and lots:** linear costs plus quadratic market impact, liquidity limits, whole lots and minimum positions.
- **Guidelines as YAML:** change portfolio rules without touching solver code. Mistakes get a message saying where.
- **Liability-driven mode:** matches duration and key-rate exposures to a schedule of future payments.
- **Diagnostics:** names the smallest set of rules that clash and the smallest change that fixes it, and explains what each binding limit costs.
- **Event-driven rebalancing:** re-optimizes on cash flows, rating changes and price moves, and logs metrics before and after.
- **Scenarios:** full repricing under stress tests and real US Treasury yield moves from 2013, 2020 and 2022.

## Results

$500M from cash, following `guidelines/core_muni.yaml`:

| | Ideal, ignoring lots | After whole lots |
|---|---|---|
| Bonds held | 879 | 376 |
| Tracking error | 12.8 bp a year | 13.3 bp a year |

In the 2022 rate-rise scenario the portfolio returns -21.94% against the benchmark's -21.92%. In liability mode, the same scenario moves a $263M liability by $56M and the surplus by under $1M.

## Try it

Needs Python 3.11 or later.

```
pip install -e ".[dev]"
python examples/build_portfolio.py
python examples/find_conflicts.py
python examples/rebalance_events.py
python examples/match_pension.py
pytest
```

[docs/GUIDE.md](docs/GUIDE.md) walks through each example without assuming any coding.

## How it works

```
bonds -> universe -> risk ----+
                              +-> optimizer (OSQP) -> trading (HiGHS) -> rebalance
YAML -> guidelines -> limits -+          |
                                    diagnostics
```

Squared risk and whole lots do not fit in one problem for these solvers, so trades are planned in three steps:

1. OSQP finds the ideal weights, counting trading costs.
2. The bonds worth a full minimum position are kept, and OSQP re-optimizes among them.
3. HiGHS rounds to whole lots, staying close to step 2's risk factor by factor.

This is a heuristic: it does not prove that no better whole-lot portfolio exists. Step 1 gives a bound, and the gap above is what lots cost.

Shadow prices come from step 1, because integer problems do not have them.

## Conventions

- Money is in $ millions, times in years, and rates and weights are decimals (0.05 is 5%). In YAML, write weights as `5%`.
- Prices are per 100 of face value. "Dirty" prices include accrued interest and "clean" prices do not.
- Yields compound twice a year. The zero curve compounds continuously.
- Tracking error is annual. It is measured in basis points (bp), and 1 bp is 0.01%.

## Limitations

- Bonds are treated as bullets. Call options, common in long municipals, are not modelled.
- Historical scenarios apply Treasury par-yield changes to synthetic bonds as if they were zero-rate changes, with spreads unchanged. They are not a backtest.
- Volatilities and correlations are assumed, not estimated.
- Taxes and the timing of settlement are ignored.

## Tech stack

Python, cvxpy, OSQP, HiGHS, pydantic, pytest, GitHub Actions

## Author

Aryan Pillai ([@Aryan-Pillai7](https://github.com/Aryan-Pillai7))
