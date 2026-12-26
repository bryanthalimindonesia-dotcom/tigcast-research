# Does the first group tell you what the next group does?

Tigcast asks how many of the first people paid and predicts how many of the next ones will. This check asks whether that works on real shoppers. The rules are in `PROTOCOL.md` and were written before the files were opened.

## Data

[RecSys Challenge 2015](https://recsys.acm.org/recsys15/challenge/), YOOCHOOSE GmbH, licence [CC BY-NC-ND 4.0](https://creativecommons.org/licenses/by-nc-nd/4.0/): the visits of one European online shop, 1 April to 30 September 2014. 9,249,729 visits, 33,003,944 clicks, 52,739 products. The shop's name is hidden and its numbers were altered by the publisher to protect it. The files are not included here, only totals.

One visit counts as one person. Somebody *saw* a product by clicking it and *paid* by buying it in the same visit. 1,978 products were new after 1 May and had at least 250 visitors. The first 50 visitors are the first group, the next 200 the second.

## Result

Split at 2014-07-04: 497 earlier products for fitting, 993 later ones for the score, 488 on both sides of the date left out.

| Prediction | Average guess | Inside its 80% range | It expects | RPS | Difference to today, 95% interval | 24 or nothing, per product |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Tigcast today, Beta(1, 1) | 15.6 | 75.6% | 84.9% | 5.02 |  | -$1.09 |
| Beta(0.5, 0.5) | 13.9 | 76.7% | 84.8% | 4.65 | -0.37 (-0.45 to -0.28) | -$1.09 |
| Beta(1, 9) | 13.5 | 77.6% | 85.0% | 4.29 | -0.73 (-0.85 to -0.61) | $4.92 |
| Plug-in k/n | 12.2 | 36.6% | 87.6% | 5.29 | +0.27 (+0.10 to +0.45) | $4.92 |
| Learned start | 11.7 | 77.8% | 85.1% | 3.88 | -1.13 (-1.35 to -0.90) | $4.92 |
| Learned start, discounted | 11.4 | 86.1% | 84.4% | 3.78 | -1.24 (-1.52 to -0.92) | $7.89 |

RPS is the ranked probability score, lower is better. The intervals come from 1,000 bootstrap samples of launch days. Money is in dollars here. The paper, the code and `RESULTS.json` count in rupiah, and $1 on this page stands for Rp10,000 there.

**The model in use fails the rule fixed in advance.** It predicted 15.6 buyers in 200 and there were 10.6, so it was 48% too high. Its range held the real number for 75.6% of the products where it expected 84.9%. Two things go wrong:

- The even start, Beta(1, 1), is too hopeful for a shop where about 1 visitor in 19 buys. It accounts for 3.4 of the 5.0 buyers too many.
- Later visitors bought less. The buying rate of visitors 1 to 50 was 6.1%, then 5.9%, 5.3%, 5.0%, 4.9% for each next 50. Together the later visitors bought at 0.86 of the first group's rate (95% interval 0.81 to 0.93), so they were 14% less keen. The model assumes one rate for everybody.

Added after the first results: with the 250 people of every product put in random order, so that the assumption is true, today's range holds the number for 86.4% of the products where it expects 85.2%. The arithmetic is right. Its average guess is still too high then, 14.5 against 10.8, because of the even start.

**The careful version** is the prediction that scored best on the earlier products: it starts from Beta(1.0148, 18.3495) and counts every person of the first group as 0.42. On the later products it was 8% too high, and its range held 86.1% where it expected 84.4%.

## What it does to orders

Fixed in advance, the paper's own example: 24 shirts or none, the paid shirts made separately, $10 to make and $15 to buy.

| | Orders | Promised chance of a loss | Really lost, 95% interval | Earned per product |
| --- | ---: | ---: | ---: | ---: |
| Today | 348 | 18.0% | 46.8% (40% to 55%) | -$1.09 |
| Careful | 142 | 28.0% | 20.4% (14% to 27%) | $7.89 |

The careful version earned $8.97 more per product (95% interval $5.14 to $12.70).

Not in the protocol, added after the first results: the website's own rule, where the paid shirts are part of the order, with 24 to 48 shirts or none, at the same prices.

| | Orders | Promised chance of a loss | Really lost, 95% interval | Promised per order | Earned per order | Earned per product |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Today | 458 | 17.2% | 45.0% (39% to 52%) | $90.88 | $19.57 | $9.03 |
| Careful | 348 | 25.4% | 28.4% (24% to 34%) | $56.54 | $54.09 | $18.96 |

The careful version earned $9.93 more per product (95% interval $7.28 to $12.46).

## Other sizes

Also added afterwards. The start and the discount stay as fitted on 50 and 200.

| First group | Next people | Products | Today: inside (expects) | Careful: inside (expects) | Today: loss promised, real | Careful: loss promised, real |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 20 | 200 | 1,019 | 68% (81%) | 86% (86%) | 13%, 55% | 33%, 30% |
| 25 | 100 | 1,209 | 80% (87%) | 86% (89%) | 25%, 62% | 32%, 29% |
| 50 | 50 | 1,293 | 86% (90%) | 89% (90%) | 17%, 34% | 22%, 13% |
| 50 | 100 | 1,126 | 80% (87%) | 86% (86%) | 20%, 48% | 26%, 23% |
| 50 | 200 | 993 | 76% (85%) | 86% (84%) | 17%, 45% | 25%, 28% |
| 50 | 500 | 822 | 62% (81%) | 82% (82%) | 16%, 35% | 18%, 17% |
| 50 | 1,000 | 720 | 63% (80%) | 82% (81%) | 8%, 15% | 14%, 12% |
| 100 | 200 | 946 | 72% (85%) | 84% (85%) | 12%, 29% | 14%, 14% |
| 100 | 400 | 840 | 64% (83%) | 83% (83%) | 10%, 23% | 12%, 13% |
| 100 | 1,000 | 715 | 58% (81%) | 77% (81%) | 9%, 11% | 13%, 10% |
| 200 | 200 | 875 | 70% (86%) | 78% (85%) | 5%, 12% | 8%, 10% |
| 200 | 800 | 729 | 56% (82%) | 73% (82%) | 6%, 7% | 8%, 6% |
| 500 | 500 | 729 | 57% (84%) | 65% (83%) | 2%, 2% | 3%, 1% |
| 500 | 1,000 | 680 | 43% (82%) | 57% (82%) | 2%, 2% | 3%, 2% |

From 200 people in the first group on, even the careful range is too narrow: the buying rate keeps drifting, and more people do not cure that.

## Limits

One shop, half a year, visits instead of people, and a web purchase instead of a pre-order. The learned start is about 1 buyer in 19, so where fewer than about 1 in 40 of the first group buy it is the more hopeful of the two; the website leaves it out there and never lets it order more. It says how far a first group can be trusted and how wide a range has to be. It does not say what share of a small brand's followers will buy, so the careful version may be wrong for them too.

## Run it

```
pip install -r requirements.txt
python test_benchmark.py
python benchmark.py --clicks yoochoose-clicks.dat --buys yoochoose-buys.dat --out RESULTS.json
```

It takes two to three minutes and 1.5 GB of memory. The first file is 1.5 GB. At the end it prints the main numbers and says whether they are the same as in the `RESULTS.json` beside it.
