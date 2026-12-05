# Adversarial Market-Making Agent (Yubi challenge, Problem 3)

A market-making agent evaluated against a real limit order book, Hawkes-driven toxic order flow,
a competing liquidity provider and a search-based adversary. Design and results: `SUBMISSION.md`.

## Run (one command, under 3 minutes)

```bash
make run
# without make:
docker build -t yubi-mm . && docker run --rm yubi-mm
```

Prints benchmark tables for 6 scenarios and a worst-case adversary search (about 13 s on a laptop). Everything is
seeded: repeated runs print identical numbers.

| command | purpose |
|---|---|
| `make test` or `docker run --rm yubi-mm python -m pytest -q` | invariant, edge-case and property tests |
| `python -m mm.run --full` | 200 episodes, 40 adversary candidates (numbers in SUBMISSION.md) |
| `python -m mm.tune` | reproduces parameter choices on training seeds 0-39 |

Local, without Docker (Python 3.12): `python -m venv .venv`, activate, `pip install -r requirements.txt`,
then `python -m pytest -q` and, with `PYTHONPATH=src`, `python -m mm.run`.

## Execution flow

```
 seed -> LOBMarketEnv.reset
   loop 200 steps:
     agent.act(obs)  -> (mode, bid distance, ask distance)
     env: refresh competitor quotes -> post our quotes (hard inventory cap)
          Hawkes arrivals -> market orders with reach R ~ Exp(k) -> OrderBook matching
          fills update cash / inventory; latent price, volatility, intensities evolve
     reward = wealth change - inventory penalty
 benchmark: terminal wealth, Sharpe, inventory, quoting ratio, 95% CI, paired differences
 adversary: seeded search over drift b, arrival rates A, depths k -> worst case per agent
```

## Layout

```
src/mm/book.py        order book: price-time priority, self-trade prevention, IOC, cancel-all
src/mm/lob_env.py     environment: Hawkes flow, adversary parameters, four quoting modes, competitor
src/mm/agents.py      fixed-spread baseline, Avellaneda-Stoikov, four-mode controller
src/mm/adversary.py   worst-case parameter search
src/mm/benchmark.py   metrics, confidence intervals, stress scenarios
src/mm/run.py         entry point
src/mm/tune.py        parameter selection on training seeds
src/mm/arl/           reference port of the paper's simplified environment (fixed, regression-tested)
tests/                unit, property-based (Hypothesis) and regression tests
```

All dependencies are pinned in `requirements.txt`; the Docker image uses `python:3.12.7-slim`.