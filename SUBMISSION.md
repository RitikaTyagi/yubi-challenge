# Problem 3 — Adversarial Market-Making Agent

**Candidate Name:** Ritika Tyagi
**Institution & Roll Identifier:** VIT Bhopal | 23BCE11115
**GitHub Repository Link:** https://github.com/RitikaTyagi/yubi-challenge
**Target Commit Hash:** [output of `git rev-parse HEAD`]

## 1. Problem Definition
Quote bid and ask prices continuously in a limit order book and earn the spread while surviving inventory risk, adverse selection from clustered one-sided ("toxic") order flow, and competing liquidity providers. Success: high risk-adjusted terminal wealth, bounded inventory, stability when parameters or competitors change.

## 2. Solution Approach with usecase
Use case: one market maker quoting one unit per side every 5 ms of simulated time.
1. Each step the agent observes time, inventory, volatility, Hawkes intensities and the competitor's quoted half-spread.
2. It computes Avellaneda–Stoikov (A-S) quotes and places them just inside the competitor.
3. A controller picks one of four modes: both sides, bid only, ask only, none.
4. Orders enter a real price-time-priority book; fills update cash and inventory under a hard inventory cap.

**Trade-offs.** I took the structure of Wang et al. (2025) (Hawkes flow, adversary-controlled parameters, four modes) but not its SAC/DQN training: slow, unstable, and hard to prove invariants for. Closed-form quotes plus rules are testable and explainable. The adversary is a seeded search, not a learned policy.

## 3. User Interface Design
Not applicable: command-line benchmark (`make run`).

## 4. System Architecture & Technical Approach
Latent price: dS = b·dt + σ·dW + 0.1·(dN_buy − dN_sell), with mean-reverting stochastic σ. Arrivals are Hawkes: dλ = 60(A − λ)dt + 40·dN (jump/decay = 0.67 < 1, stationary). A market order has reach R ~ Exp(k) and executes only within R of S, so a quote at distance δ is reachable with probability e^(−kδ) (the paper's fill model), but through real matching: a better-priced or earlier competitor order can absorb it. A-S: reservation price S − qγσ²(T−t); half-spread γσ²(T−t)/2 + ln(1+γ/k)/γ, capped just inside the competitor; inventory skew q·γσ²(T−t) applied after the cap. Integer-tick prices, heaps plus FIFO queues per level, NumPy, seeded generators.

## 5. Invariants, Concurrency & Edge Conditions
Guaranteed: book never crossed; quantity conserved (submitted = 2·filled + resting + cancelled + discarded); no self-trades; |inventory| ≤ cap; fills never better than quoted; rewards plus penalties equal terminal wealth; same seed, same results. 33 tests (including Hypothesis property tests on random order flow) cover self-trade prevention, IOC remainders, cancel-all, price priority against a competitor, extreme-adversary corners where the cap is reached, no-quote mode, Hawkes stationarity, and adaptation to a tighter competitor.

## 6. Empirical Benchmarks & Performance Metrics
Setup: T = 1, dt = 0.005 (200 steps), S0 = 100, σ = 2, cap 20, competitor ±1.0 size 1, unit-size orders. Parameters tuned on seeds 0–39 (`mm.tune`); results on 200 unseen seeds (10000–10199), 95% CI.

| scenario | fixed spread | A-S | A-S + controller |
|---|---|---|---|
| nominal wealth (Sharpe) | 7.13±1.21 (0.82) | 5.15±0.43 (1.65) | 4.71±0.40 (1.64) |
| competitor 0.6 | 0.00 (no fills) | 2.83±0.32 (1.22) | 2.63±0.28 (1.30) |
| buy pressure (drift +5) | −4.54±3.17 | 3.33±0.65 | 3.18±0.59 |
| searched worst case | −5.72±3.73 | 2.47±0.57 | 2.45±0.52 |

A-S earns less mean wealth than the tuned fixed spread at nominal (paired −1.99±1.09) but doubles Sharpe and halves mean absolute inventory (4.2 vs 1.9). Runtime of `make run` (quick mode): 12.9 s on my laptop.

## 7. Trade-Off Analysis & Scalability Limits
Chosen: interpretability and provable invariants over learned adaptivity; synthetic over real data. The toxicity rules add almost nothing nominally (Sharpe 1.64 vs 1.65) and act as a safety net. At 10× scale the bottlenecks are `cancel_all` and `orders_of` scanning every resting order, linear removal inside a price level, and per-step Python overhead. Remedies: per-owner order index, linked-list queues or my C++ matching engine, multi-process seeds. RL (SAC/DQN) is the natural extension once real order-flow data exists.

## 8. AI Assistance Audit Log (Mandatory)
Tools: Claude (Anthropic) for design, code and review.
1. A starting implementation of the paper's environment had three flaws: reward measured wealth after fills, so spread income never reached the reward (summed rewards −43.5 vs terminal wealth +4.9); Hawkes jump 10 over decay 1.5 gave branching ratio 6.7 and intensity exploding to ~700; the fill model ignored the adversary's depth k. Diagnosis: compare summed rewards with terminal wealth, then inspect intensity. Fix: snapshot wealth before fills, the paper's Hawkes form, regression tests that fail on the old code.
2. Claude's first agents ignored the book, so against a tighter competitor they earned exactly zero. Found by a stress scenario; fixed by observing the competitor's spread and quoting inside it (regression test added).