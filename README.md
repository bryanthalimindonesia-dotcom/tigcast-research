# Tigcast and the first stock order

Code and data for the working paper *Tigcast and the first stock order: when should a small clothing brand use sales data from another product?* by Bryant Joshua Halim (December 2026).

A supplier may require a small brand to order at least 24 shirts before the brand has good evidence it can sell even 16. The paper turns a small paid pre-order into an order size with a beta-binomial forecast, a supplier minimum and a cash limit, then asks when borrowing sales history from an older product helps and when it hurts.

- Paper: [Tigcast-and-the-first-stock-order.pdf](Tigcast-and-the-first-stock-order.pdf) (14 pages, 31 December 2026)
- The tool built on it: https://tigcast.app/?lang=en (free; the demo needs no sign-up)

## Reproduce the results

The paper's own numbers need only Python 3's standard library. The retail benchmark and the check on real shoppers need the packages in their `requirements.txt`.

```
python reproduce.py      # recreates numerical_results.json: Table 1 (three starting priors and the simple rules),
                         # the Monte Carlo check (Table 4), the Section 5 example with its conflict checks, paid shirts
                         # and later buyers, every weight from 1 to 20 (Figure 2) and the one-launch odds in Section 8.3
python make_figures.py   # rewrites figures/fig-*.tex from reproduce.py and the two RESULTS.json files
pdflatex tigcast.tex     # run twice; builds the paper from source, including the figures
```

`reproduce.py` sums every possible pilot outcome exactly, so its numbers carry no simulation error; the 640 random pilots (seed 27) are only a check on that. Running it recreates `numerical_results.json` byte for byte.

## Later buyers

The main model assumes the people who see the shirt after the pre-order buy at the same rate as the pre-order buyers. Section 5 of the paper also asks what happens when they buy at θ times that rate, and `later_buyers` in `numerical_results.json` has those numbers (binomial thinning of the 200-person forecast; θ = 1 is the main model). With h = 10 and m = 5, ordering 24 stops paying once θ falls below 0.881; with h = 16 it stops paying below 0.992. With the paid shirts in the same order and no older shirt, it stops below 0.905. The same setting is in the Tigcast engine (version 0.3.0).

## A check on real shoppers

`real_shoppers/` (Section 6 of the paper) tests this on the visits of one European online shop (RecSys Challenge 2015). For 993 new products, the first 50 visitors stand in for the pre-order and the next 200 for the later audience.

The paper's model guessed too high. It expected 15.6 buyers in the second group and there were 10.6, so it was 48% off. About two thirds of that comes from the uniform starting prior. The rest comes from later visitors, who were 14% less keen. Of the 24-shirt orders the model advised, 47% lost money where it expected 18%. A more careful version, fitted on earlier products only, expected 11.4 buyers, and 20% of its orders lost money where it expected 28%.

The rules were written down before the data was opened ([PROTOCOL.md](real_shoppers/PROTOCOL.md)). The [results](real_shoppers/README.md) say what was added afterwards. This is one web shop, so the careful version may be wrong for a small brand too.

## What is in here

| Path | What it is |
| --- | --- |
| `reproduce.py` | The simulation study, the worked 24-shirt example and every check around it |
| `numerical_results.json` | The numbers behind the paper's simulation, worked example and test plan |
| `make_figures.py`, `figures/` | The figures, generated from the results |
| `tigcast.tex` | The paper's LaTeX source |
| `visuelle/` | The retail benchmark (Section 7): code, protocol, tests and aggregate scores |
| `real_shoppers/` | The check on real shoppers (Section 6): rules, code, tests and totals |
| `check_visuelle.py` | Checks the benchmark scores quoted in the paper |
| `BreakEven.lean`, `Lean-verification.txt` | A short formal check of the break-even arithmetic in Eq. (5) |

The VISUELLE 2.0 input files are not included; request them from the dataset's authors (Skenderi et al., 2022). The files of the [RecSys Challenge 2015](https://recsys.acm.org/recsys15/challenge/) are not included either (licence CC BY-NC-ND 4.0), only totals. No records from Indonesian sellers are used anywhere in this repository.

## Cite

See [CITATION.cff](CITATION.cff), or:

> Halim, B. J. (2026). *Tigcast and the first stock order: When should a small clothing brand use sales data from another product?* Working paper. https://tigcast.app/benchmarks/first-stock-order.pdf

## Licence

Code: MIT (see [LICENSE](LICENSE)). Paper and figures: CC BY 4.0.

Questions and corrections are welcome as GitHub issues or at official.tigcast@gmail.com.
