# Does the first group tell you what the next group does?

Protocol fixed on 26 December 2026, before any buying outcome was computed. The files had been downloaded but not opened.

Changed once, the same evening and still before the files were opened: the test on a made-up shop showed that a range which is exactly right holds the number more than 80% of the time when the counts are small, because buyers are whole numbers. The share inside is therefore compared with the share the prediction itself expects.

## Question

A seller shows an offer to `n` people and `k` of them pay. Tigcast predicts how many of the next `N` people pay. It assumes that the next people buy at the same rate as the first ones. Is its 80% range right about 80% of the time for real shoppers? Would its order advice have earned more than simple rules?

## Data

RecSys Challenge 2015 (YOOCHOOSE): clicks and purchases of one European online shop, April to September 2014. `yoochoose-clicks.dat` gives session, time, item and category. `yoochoose-buys.dat` gives session, time, item, price and quantity.

- One session counts as one person. The files do not link the visits of one person, so somebody who comes back counts again.
- A session *saw* a product if it clicked it at least once. It *paid* if the same session has a purchase record for the same product. Quantity is ignored: this is buyers, not pieces.
- Purchases without a click on that product in the same session are left out, because the number of people who saw it would be unknown.

## Products

- **Main set, new products:** first click on or after 1 May 2014, so there was no click in the first 30 days of the data. At least 250 sessions saw it.
- **Second set, all products** with at least 250 sessions, from their first click in the data.

For every product the sessions are ordered by the time of their first click on it. The first `n = 50` are the first group and the next `N = 200` the second group. These are the sizes of Tigcast's own example. Second pair of sizes: `n = 100`, `N = 400`.

## Split

New products are split by date. *Earlier* products had their 250 sessions complete before the split date. *Later* products were first clicked on or after it. The split date is the median first-click date. Products that fall across it are left out and counted. Anything that is fitted is fitted on earlier products and scored once on later ones.

## Predictions compared

1. Tigcast today: starts from Beta(1, 1).
2. Beta(0.5, 0.5).
3. Beta(1, 9). Numbers 1 to 3 are the three starting points in the paper.
4. Learned start: Beta(a, b) fitted to the first-group counts of earlier products (maximum likelihood).
5. Learned start with a discount: the first group counts as `d * n` people, `0 < d <= 1`, with `d` chosen by the likelihood of the second-group counts of earlier products.
6. Plug-in: binomial with rate `k / n`, no uncertainty about the rate.

## Scores

- Share of products whose real number of buyers lies inside the 80% range (10th to 90th percentile, both included), and the shares below and above it. Next to it the share the prediction itself expects inside, which is 80% or more.
- Average predicted number of buyers against the average real number.
- Ranked probability score, lower is better, with the difference to Tigcast today. 95% intervals from 1,000 bootstrap samples of launch days.
- The same by `k`, the number of buyers in the first group.
- **Order test** with the paper's prices: sells for Rp150,000, costs Rp100,000, supplier minimum 24, budget for 24. Every rule either orders 24 or nothing. What it would have earned is `150,000 * min(real buyers, 24) - 100,000 * 24`. Compared: Tigcast, plug-in, always 24, never. All second-group numbers are real.

## What the result changes, decided in advance

- If the share inside today's range is within 5 points of what it expects itself for later products, and the average prediction is within 10% of the real average, the model stays as it is and the check is published.
- Otherwise the prediction with the best score on earlier products is the candidate for a change, and its score on later products is reported whatever it is.

## Limits known in advance

One shop, one half-year, online visits instead of an offer sent to a list, and sessions instead of people. A purchase in a web shop is not a pre-order. The study can show whether first groups predict next groups, and how wide the range has to be. It cannot show what share of a small brand's followers will buy.

Only totals and code are published. No session, product or price from the files goes on the website.
