"""Entry point: `make run` / `docker run` executes the benchmark end to end.

Default (quick) mode finishes in well under 3 minutes. `--full` uses more episodes
and a larger adversary search (the numbers quoted in SUBMISSION.md).
Everything is seeded, so repeated runs print identical numbers.
"""
from __future__ import annotations

import argparse
from typing import Dict

from mm.adversary import search_worst_case
from mm.agents import default_agents
from mm.benchmark import evaluate, paired_difference, scenarios
from mm.lob_env import EnvConfig

TEST_SEED0 = 10000  # benchmark seeds are disjoint from the tuning seeds (0-39)


def _row(agent, r) -> str:
    return (f"| {agent.name:<22} | {r['wealth_mean']:7.2f} ±{r['wealth_ci95']:.2f} | {r['sharpe']:5.2f} "
            f"| {r['abs_inventory_mean']:5.2f} | {r['quoting_ratio']:.2f} | {r['fills_mean']:5.1f} |")


HEADER = ("| agent                  | terminal wealth (±95% CI) | Sharpe | mean abs inv | quoting ratio | fills |\n"
          "|------------------------|---------------|--------|-------|------|-------|")


def main(argv=None) -> Dict:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--episodes", type=int, default=100, help="episodes per scenario")
    ap.add_argument("--search", type=int, default=20, help="random adversary candidates per agent")
    ap.add_argument("--full", action="store_true", help="200 episodes, 40 candidates")
    args = ap.parse_args(argv)
    episodes, n_search = (200, 40) if args.full else (args.episodes, args.search)

    cfg = EnvConfig()
    agents = default_agents(cfg.max_inventory)
    seeds = range(TEST_SEED0, TEST_SEED0 + episodes)
    print(f"Market-making benchmark: {episodes} episodes/scenario, seeds {seeds.start}-{seeds.stop - 1}, "
          f"dt={cfg.dt}, T={cfg.T}, max_inventory={cfg.max_inventory}")
    out: Dict = {"scenarios": {}, "worst_case": {}}

    for name, sc in scenarios(cfg).items():
        print(f"\n### {name}\n{HEADER}")
        results = {}
        for ag in agents:
            r = evaluate(ag, sc["cfg"], seeds, adv=sc.get("adv"), sigma=sc.get("sigma"))
            results[ag.name] = r
            print(_row(ag, r))
        d = paired_difference(results["avellaneda_stoikov"]["wealth"], results["fixed_spread"]["wealth"])
        print(f"paired difference in terminal wealth, A-S minus fixed spread: {d['mean']:+.2f} ± {d['ci95']:.2f}")
        out["scenarios"][name] = {k: {m: v for m, v in r.items() if m != "wealth"} for k, r in results.items()}

    print(f"\n### worst-case adversary search ({n_search} random candidates + 8 corners per agent)")
    print("| agent                  | worst b | A_buy/A_sell | k_buy/k_sell | nominal wealth | worst-case wealth (±CI) | worst Sharpe |")
    print("|------------------------|---------|--------------|--------------|----------------|-------------------------|--------------|")
    for ag in agents:
        adv, _, _ = search_worst_case(ag, cfg, n_candidates=n_search)
        nominal = evaluate(ag, cfg, seeds)
        worst = evaluate(ag, cfg, seeds, adv=adv)
        print(f"| {ag.name:<22} | {adv.b:+6.1f}  | {adv.A_buy:4.1f}/{adv.A_sell:<4.1f}    | "
              f"{adv.k_buy:4.2f}/{adv.k_sell:<4.2f}    | {nominal['wealth_mean']:14.2f} | "
              f"{worst['wealth_mean']:8.2f} ±{worst['wealth_ci95']:.2f}          | {worst['sharpe']:12.2f} |")
        out["worst_case"][ag.name] = {"adversary": adv.__dict__, "nominal": nominal["wealth_mean"],
                                      "worst": worst["wealth_mean"], "worst_sharpe": worst["sharpe"]}
    return out


if __name__ == "__main__":
    main()