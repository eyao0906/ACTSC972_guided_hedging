# ACTSC 972 Option (b) — Speaker Notes

## Slide 1 — Does the Timing of Volatility Matter?

"We investigate whether the timing of volatility changes the tail risk of dynamically hedging a European call.

We compare two volatility profiles. One has 30 percent annualized volatility in the first half of the trading horizon and 10 percent in the second half. The other reverses the order.

Both have exactly the same integrated variance, so they generate the same theoretical terminal stock-price distribution. The difference lies in how prices evolve before maturity.

Our hypothesis is that large price movements near maturity create greater hedging risk because fewer rebalancing opportunities remain.

We keep the neural network weights, premium, transaction costs, and delta benchmark assumptions fixed."

## Slide 2 — Late Volatility Raises Tail Risk — Especially for Delta Hedging

"Here we evaluate 95 percent expected shortfall, the average loss in the worst five percent of simulated outcomes.

Each scenario uses 20,000 test paths, and both hedges are evaluated on the same stock-price paths within a scenario.

Our main comparison is between high volatility early and high volatility late. Their total integrated variances are identical.

For the neural hedge, expected shortfall increases from 1.8797 to 2.0940 when high volatility is shifted toward maturity. That is an increase of 0.2143 currency units.

For Black-Scholes delta hedging, expected shortfall rises from 1.8926 to 2.5934, an increase of 0.7009.

The neural strategy therefore exhibits a substantially smaller ES response to volatility timing in this simulation.

The transaction-cost panel also shows that the neural hedge incurs lower average trading costs in both varying-volatility scenarios.

The constant 20 percent case is useful context, but it has lower total integrated variance, so it is not part of our primary controlled comparison."

## Slide 3 — Why Does Volatility Timing Matter?

"Why can hedging losses differ if the terminal stock-price distributions are identical?

The reason is that dynamic hedging depends on the entire price path, not only the option payoff at maturity.

A hedge accumulates trading gains over time. Positions change as stock prices evolve, and each rebalancing trade incurs transaction costs. Consequently, the timing of price movements affects the final hedging loss.

Large price changes near maturity can be especially difficult for discrete hedging because the option's delta may respond rapidly, while little time remains for later adjustments.

This is consistent with the observed increase in expected shortfall under late-high volatility.

The neural hedge was trained specifically to reduce tail losses while accounting for transaction costs, rather than simply tracking the theoretical Black-Scholes delta. This may contribute to its smaller sensitivity to volatility timing.

However, we cannot isolate that mechanism from the current experiment alone.

There are important limitations. The stock prices follow simulated geometric Brownian motion. We use one trained neural network and one test sample. Moreover, the neural hedge was trained under constant 20 percent volatility, and the delta benchmark retains that fixed volatility assumption.

Neither hedge is fully adapted to the actual changing volatility environment.

Therefore, we do not claim neural hedging is universally superior.

Our central finding is narrower: even with identical integrated variance, the timing of volatility changes dynamic hedging tail risk, and in this experiment the neural hedge is less sensitive to the change."

## Possible audience question

**Question:** If the terminal stock-price distributions are identical, why aren't hedging losses identical?

**Answer:** Hedging losses depend on intermediate prices and trading decisions, not just the terminal payoff. Accumulated trading gains and transaction costs depend on when stock-price movements occur. Therefore, equal terminal distributions do not imply equal distributions of hedging losses.
