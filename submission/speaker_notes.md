# ACTSC 972 Option (b) — Speaker Notes

## Slide 1 — Does the Timing of Volatility Matter?

Our research question is whether the timing of volatility changes the tail risk of dynamically hedging a short European call.

We compare two volatility profiles. One has 30 percent annualized volatility in the first half of the trading horizon and 10 percent in the second half. And the other reverses the order.

Under the GBM model, both have exactly the same integrated variance over the trading horizon, so they imply the same theoretical terminal stock-price distribution. However, the stock-price paths leading to maturity are different.

We hypothesize that late volatility produces higher expected shortfall because fewer rebalancing opportunities remain. So we expect this increase to be smaller for the neural hedge than for conventional delta hedging.

We keep the neural network weights, option premium, transaction costs, and delta benchmark assumptions fixed, with no additional training.

## Slide 2 — Late Volatility Raises Tail Risk — Especially for Delta Hedging

Here we report 95% expected shortfall, which measures the average loss in the worst 5% of outcomes, using 20,000 test paths per scenario.

Starting with the table. When volatility is high early in the trading horizon, both hedges perform similarly. The neural hedge has an ES of approximately 1.88, compared with 1.89 for delta hedging.

However, when volatility is high late in the horizon, neural ES rises to roughly 2.09, while delta ES increases much further to 2.59. In other words, shifting high volatility toward maturity increases ES by only 0.21 for the neural hedge, compared with 0.7 for delta hedging, which is more than three times as much.

From the plots, the left panel shows that both strategies have higher tail risk under late volatility scenario, but delta hedging deteriorates much more sharply.

The right panel shows average transaction costs. It shows that the neural hedge incurs lower average trading costs under both volatility profiles, with a smaller increase when volatility shifts later. 

Overall, these results suggest that late volatility is more difficult to hedge, but the trained neural strategy is less sensitive to its timing in this simulation.

The constant 20 percent case has lower total integrated variance, so it is not part of our primary controlled comparison.

## Slide 3 — Why Does Volatility Timing Matter?

So Why do hedging losses differ when the terminal stock-price distributions are identical?

The reason is that while the option payoff depends only on the terminal stock price, hedging gains depend on the stock holdings and price movements throughout the trading horizon. Each position adjustment also incurs transaction costs. Therefore, even with identical terminal-price distributions, different volatility timing can produce different hedging losses.

When large price movements occur near maturity, the call's delta can change rapidly, especially near the strike. With discrete trading, fewer opportunities remain to adjust the hedge, potentially increasing tail losses. This helps explain the higher expected shortfall we observed under late-high volatility.

Large price changes near maturity can be especially difficult for discrete hedging because the option's delta may respond rapidly, while little time remains for later adjustments.

The neural hedge was trained to minimize expected shortfall while accounting for transaction costs, rather than directly replicating Black–Scholes delta. This may explain its smaller increase in tail risk and lower average trading costs.

As for limitations, our experiment uses simulated GBM, only one trained network, and one test sample. Both hedges also retain assumptions based on constant 20% volatility rather than explicitly adapting to the changing volatility regime.

Overall, volatility timing matters for dynamic hedging risk even when integrated variance is identical, and the neural hedge demonstrated greater resilience to late volatility in this simulation.

## Possible audience question

**Question:** If the terminal stock-price distributions are identical, why aren't hedging losses identical?

**Answer:** Hedging losses depend on intermediate prices and trading decisions, not just the terminal payoff. Accumulated trading gains and transaction costs depend on when stock-price movements occur. Therefore, equal terminal distributions do not imply equal distributions of hedging losses.
