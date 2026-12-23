# Guide: build your own strategy without writing code

You edit a text file. The library works out what to buy and sell. All bonds here are
synthetic, so use this to learn how rules behave, not to make real trades.

Run the commands from the project folder.

## Words you need

| Word | Meaning |
|---|---|
| Benchmark | The market basket you are trying to match |
| Tracking error | How far your return typically drifts from the benchmark's in a year. 10 bp = 0.10% |
| bp (basis point) | One hundredth of a percent |
| Duration | How much prices fall when rates rise. Duration 10: rates up 1%, price down about 10% |
| Rating | AAA is safest, then AA, A and BBB |
| Lot | Bonds are traded in fixed chunks, here $100,000 of face value |

## Example 1: build a portfolio

```
python examples/build_portfolio.py
```

It follows `guidelines/core_muni.yaml`. Copy that file, change it, and pass your copy:

```
python examples/build_portfolio.py my_rules.yaml 250
```

The last number is the money to invest, in $ millions.

| To do this | Write this |
|---|---|
| Hold no more than 3% in any bond | `position: {max: 3%}` |
| Hold no more than 10% in any state | `state: {each_max: 10%}` |
| Hold no Illinois bonds | `state: {groups: {IL: {max: 0%}}}` |
| Hold at least 30% in AAA | `rating: {groups: {AAA: {min: 30%}}}` |
| Stay within 3% of the benchmark in every sector | `sector: {band: 3%}` |
| Stay within half a year of the benchmark's duration | `duration: {band: 0.5}` |
| Trade less, and accept looser tracking | `trading: {cost_aversion: 20}` |

Weights are shares of the portfolio. A `band` is the distance allowed from the benchmark, and
the duration band is in years. Everything under `trading` is in $ millions, so `lot_musd: 0.1`
means chunks of $100,000, and `min_position_musd: 1` means hold at least $1M of a bond or none.

Each section can appear only once, so put all of a section's settings together. If you
misspell something or write `5` instead of `5%`, you get a message saying where.

**Reading the result.** "What is holding it back" lists the rules that cost the most. If
raising the BBB limit by 1 percentage point would cut tracking error by about 4.65 bp, that
rule matters. One worth 0.01 bp does not.

## Example 2: find out why rules cannot be met

```
python examples/find_conflicts.py my_rules.yaml
```

With no file, it uses a deliberately impossible one, and names the rules that clash:

```
These rules cannot all be met together:
  - rating AAA at least 60%
  - rating AA at least 55%
```

It then gives the smallest change that would work. Removing any one rule in a group
settles that clash.

## Example 3: react to events

```
python examples/rebalance_events.py
```

Edit `examples/events.yaml` to describe what happens:

```yaml
- {kind: cash_flow, amount_musd: 20}                        # $20M arrives
- {kind: rating_change, issuer: ISS0023, rating: BBB}       # a downgrade
- {kind: price_move, rates_bp: 50, spreads_bp: {BBB: 40}}   # rates up 0.5%, BBB hit harder
```

After each one you see the portfolio before and after trading. Limits broken by the event
should be repaired. If they cannot be, nothing is traded and it tells you why. To keep a
log, name an events file and a log file:

```
python examples/rebalance_events.py examples/events.yaml log.jsonl
```

## Example 4: cover future payments

```
python examples/match_pension.py
```

Use this when you owe known amounts in the future. List them in a copy of
`guidelines/pension.yaml`:

```yaml
liabilities:
  payments:
    - {year: 5, amount_musd: 40}
    - {year: 10, amount_musd: 60}
```

The portfolio is built to rise and fall with the value of those payments. In the results,
look at `surplus_musd`: it should stay small even when the other two columns are large. The
"Credit scare" row is the exception, because the payments have no credit risk and the bonds do.
