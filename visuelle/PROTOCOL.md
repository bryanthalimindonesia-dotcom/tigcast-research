# VISUELLE 2.0: new-product image benchmark

Protocol fixed on 4 November 2026 before embedding, model fitting or scoring. This is a new experiment, not a reproduction of the unprovided code behind the user's 4,283/536/536 table.

## Question and scope

Do product photographs improve predictions over tags and simple baselines for new products at one Italian retailer? Do nonnegative similarity weights chosen using validation data beat equal weights? Neither an image similarity nor predicted sales is a buying probability for another brand.

## Source and target

Read the user's `visuelle2/sales.csv` (raw sales, not normalized `stfore_*` values). Group by product image path, which must map uniquely to a product ID. Use the earliest recorded shop release date per product. Only shops releasing on that SAME date contribute to its target: the mean of week 0 + week 1 sales across those shops. Require both weekly entries to be finite and nonnegative; exclude a product if any initial-cohort row fails. Do not replace missing with zero. Record excluded products.

The target is **observed sales in the first two reported weekly bins per recorded initial shop**, conditional on being in this catalogue. We assume these bins start at the recorded release date and mature after 14 days; exact publication timestamps are not provided. It is not uncensored demand or a calibrated purchase probability. No exposure data, complete stockout flag or all-zero product-shop population is established. The first cohort also does not prove planned prelaunch shop allocation. Shop count is never a predictor.

## Split and information availability

- Training: launch before 2018-11-26, first-two-week outcome complete by 2018-11-26.
- Validation: launch on/after 2018-11-26 and before 2019-05-27, outcome complete by 2019-05-27.
- Final test: launch on/after 2019-05-27.
- A target becomes available at launch + 14 days. Products in the boundary gaps are excluded and reported. No day is split between partitions. Exact duplicate photo bytes across partitions are kept only in the earliest partition. Other near-duplicate designs cannot be ruled out.
- Validation chooses weights and number of neighbours. Freeze settings, refit the reference catalogue on training + validation, then score the final test once. Each product has exactly one target and partition. No outcome from the final test enters fitting, scaling or selection.
- The official files are a short-observation forecasting split, not this new-product protocol. Repeated products across their shop rows do not make the original task invalid.

## Frozen image representation

Torchvision MobileNetV3 Small, `IMAGENET1K_V1`, evaluation mode, frozen parameters. Remove the classifier; global-average-pool features to 576 numbers, L2-normalize. Use official resize/crop/normalization with transparent images composited over white. No sales labels train this encoder. Hash every successfully decoded source image and the weights; save the ordered image-path/vector mapping. Exclude unreadable photos from ALL methods, record each exclusion, and do not force truncated files to decode. This image-integrity rule was added after initial encoding found a corrupt PNG, before any fitting or outcomes were scored. This is one inexpensive image baseline, not proof about all vision models. External pretraining provenance may include unknown overlaps.

## Predictors and models

- Global median and category median of training targets (unknown category uses global median).
- Three tag distances: category, colour, fabric (equal known values 0; unknown or unequal 1).
- Image distance: `(1 - cosine)/2`.
- Timing distance: circular week-of-year distance `(1 - cos(angle difference))/2`. No ordinal year trend.
- **Retrospective sensitivity only:** initial-cohort median normalized price and strictly lagged Google Trends. Price timestamps and vintage Trends availability are not verified. They must not be promoted as prospectively available signals. Use 4/8-week prelaunch category/colour/fabric trend summaries, at least 7 days lag; -1 means missing. Train-only IQR scaling, cap pairwise differences at 1, unknown comparisons distance 1.
- Equal-weight versus validation-weighted nearest-neighbour prediction. `distance = sum(w_g * distance_g)`, `w_g >= 0`, `sum(w_g)=1`. Prediction is `expm1(mean(log1p(target of k nearest training products)))`. This is a geometric-scale smoother; weights measure this model's validation usefulness, not causal effects.
- `k` candidates 15, 50, 150. Weight candidates: equal, every single-group vertex, and 48 seeded Dirichlet draws (seed 20261104); select by validation MAE in target units. Equal weights tune k over the same grid. Ties use candidate order. No test-driven retries or widening searches.
- Compare tags, image alone, tags + image, tags + image + timing, then the price/Trends sensitivity. Keep all methods in the report, even when baselines win. The main validation selection excludes retrospective sensitivities.

## Reporting

MAE and RMSE in observed units per initial shop; Spearman rho is in [-1,1] (negative means reversed ranking; zero need not mean independence). Also log1p MAE. Paired test-error differences for image-added vs tags and learned vs equal weights, with 1,000 release-date-cluster bootstrap samples, seed 20261104. These intervals condition on one retailer and test era; they do not establish cross-brand transfer. Preserve every prediction, split, exclusion, candidate score and input hash locally.

## Publication and inventory boundary

The supplied files support local research. The official access form provides no clear public redistribution or commercial reuse grant. Publish aggregate results, our code and protocol only. Do not put photos, customer rows, product-level sales, per-product vectors or trained reference catalogues in the website/source bundle. No customer table is needed or opened by this experiment. The live planner continues to use the seller's scenarios/history or measured purchases. A photo score must not set Beta parameters or stock quantities without a separately validated seller conversion model.

Source: Skenderi et al. (2022), *The Multi-Modal Universe of Fast-Fashion: The Visuelle 2.0 Benchmark*, CVPR Workshops, pp. 2241–2246. https://humaticslab.github.io/forecasting/visuelle
