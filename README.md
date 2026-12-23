# bond-portfolio-optimizer

A Python library for constructing and rebalancing fixed-income portfolios. It builds bond portfolios that track a benchmark while respecting investment guidelines, transaction costs, and liquidity limits.

> **Status:** early development. The features below are the planned scope and are not implemented yet.

## Planned features

- **Portfolio construction:** minimize tracking error to a benchmark under duration, sector, issuer, state, and credit-rating limits, on a universe of 2,000 bonds.
- **Trading costs and lots:** linear costs plus quadratic market impact, liquidity limits, and minimum lot sizes.
- **Guidelines as YAML:** change portfolio rules without touching solver code.
- **Liability-driven mode:** match duration and key-rate exposures to a liability cash-flow schedule.
- **Diagnostics:** name the conflicting constraints when a problem is infeasible, and explain binding constraints in plain language.
- **Event-driven rebalancing:** re-optimize on cash flows, rating changes, and price moves, with validated inputs and logged before/after metrics.
- **Scenario validation:** test portfolios against historical and stress scenarios.

## Tech stack

Python, cvxpy, OSQP, HiGHS, pytest, GitHub Actions

## Author

Aryan Pillai ([@Aryan-Pillai7](https://github.com/Aryan-Pillai7))
