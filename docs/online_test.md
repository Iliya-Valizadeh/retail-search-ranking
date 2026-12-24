# How I would test the new ranking on real shoppers

A better score on judged searches does not prove that shoppers buy more. This is the test I would run before switching it on for everyone. It has not been run, because this project has no shoppers.

## The test

- **Who:** shoppers are split in half at random, by person and not by search, so nobody sees two different rankings.
- **Main measure:** the share of searches that end with something added to the cart.
- **Must not get worse:** the time to show results, the share of searches with no click, and returns.
- **Decision:** switch if the 95% interval for the main measure is above zero and nothing on the second list got worse.

## How long it takes

The number of searches each half needs to notice a change 80% of the time, from my [A/B testing toolkit](https://github.com/Iliya-Valizadeh/ab-testing-toolkit). The 5% and 10% starting points are examples, not real store numbers.

| Starting rate | To see a 10% rise | 5% rise | 2% rise | 1% rise |
|---|---|---|---|---|
| 5% of searches | 31,231 | 122,121 | 752,700 | 2,996,695 |
| 10% of searches | 14,749 | 57,760 | 356,332 | 1,419,070 |

One shopper makes several searches, so the real test needs more than this. The table treats every search as separate.

## Mistakes this plan avoids

- **Stopping early.** Checking every day and stopping at the first good result gives a false win 22% of the time in the toolkit's simulation. The end date is set before the start.
- **Picking the best of many measures.** One main measure is named before the test.
- **Trusting the average.** I would read rare searches, long searches and "without" searches on their own, because those changed the most in the offline test.
- **Slow answers hiding a better ranking.** A slower page can lose sales by itself, so the old ranking gets the same delay for a few days first.
