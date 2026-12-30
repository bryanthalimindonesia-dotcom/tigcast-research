"""Reproduce the Tigcast portfolio's synthetic experiments with Python 3 (stdlib).

Run: python reproduce.py
Writes numerical_results.json beside this file. Currency values are nominal IDR.
No customer, sales or external microdata are needed.
"""

import json
from functools import lru_cache
from math import comb, fsum, isclose, sqrt
from pathlib import Path
from random import Random
from statistics import mean, median, stdev


PRICE = 150_000
UNIT_COST = 100_000
MAX_UNITS = 24
HISTORY = (0.06, 0.22)
WORLD_RATES = {
    "Aligned": (0.06, 0.22),
    "Uninformative": (0.14, 0.14),
    "Conflicting": (0.22, 0.06),
}
REPEATS, SEED = 640, 27
PILOT, FUTURE, STRENGTH = 40, 100, 10


def binomial(n, rate):
    return [comb(n, k) * rate ** k * (1 - rate) ** (n - k) for k in range(n + 1)]


def thin(pmf, theta):
    """Forecast for people who buy at theta times the pilot's rate (binomial thinning).

    Each buyer in the original forecast still buys with probability theta, so for a
    beta-binomial forecast the later rate is theta * p. At theta = 1 the forecast is
    returned unchanged, which keeps every other number in this file as it was.
    """
    if theta == 1:
        return list(pmf)
    out = [0.0] * len(pmf)
    for x, mass in enumerate(pmf):
        if mass:
            for d, share in enumerate(binomial(x, theta)):
                out[d] += mass * share
    return out


def predictive(n, alpha, beta):
    """Adjacent-probability recurrence, independent of the course's log-Beta method."""
    weights = [1.0]
    for k in range(n):
        ratio = ((n - k) / (k + 1)) * ((k + alpha) / (n - k - 1 + beta))
        weights.append(weights[-1] * ratio)
    normalizer = fsum(weights)
    return [w / normalizer for w in weights]


def order_values(probabilities):
    """V(q+1)-V(q) = price * P(D>=q+1) - unit cost, beginning from V(0)=0."""
    survival = fsum(probabilities)
    values = [0.0]
    for q in range(1, MAX_UNITS + 1):
        survival -= probabilities[q - 1]
        values.append(values[-1] + PRICE * survival - UNIT_COST)
    return values


def choose(values, minimum):
    feasible = [0, *range(minimum, MAX_UNITS + 1)]
    return max(feasible, key=values.__getitem__)  # smaller order wins exact ties


@lru_cache(maxsize=None)
def chosen_order(k, center, weight):
    alpha = 1 + k + weight * center
    beta = 1 + PILOT - k + weight * (1 - center)
    return choose(order_values(predictive(FUTURE, alpha, beta)), 12)


def group_options(rate, historical_center):
    """Rows contain the regrets of the no-history, pooled, and group-matched policies."""
    true_values = order_values(binomial(FUTURE, rate))
    oracle = choose(true_values, 12)
    centers_weights = [(0, 0), (mean(HISTORY), STRENGTH), (historical_center, STRENGTH)]
    return [
        [true_values[oracle] - true_values[chosen_order(k, c, m)] for c, m in centers_weights]
        for k in range(PILOT + 1)
    ]


def finite_population(options, rates, column):
    differences, local_regrets, historical_regrets, masses = [], [], [], []
    for rate, rows in zip(rates, options):
        for mass, row in zip(binomial(PILOT, rate), rows):
            masses.append(mass / len(rates))
            local_regrets.append(row[0])
            historical_regrets.append(row[column])
            differences.append(row[column] - row[0])
    assert isclose(fsum(masses), 1.0, abs_tol=1e-12)

    def expectation(values):
        return fsum(m * v for m, v in zip(masses, values))

    return {
        "mean_regret_difference": expectation(differences),
        "mean_local_regret": expectation(local_regrets),
        "mean_historical_regret": expectation(historical_regrets),
        "prob_less_regret": expectation(x < 0 for x in differences),
        "prob_equal_regret": expectation(x == 0 for x in differences),
        "prob_more_regret": expectation(x > 0 for x in differences),
    }


def analyze_world(rates):
    options = [group_options(rate, center) for rate, center in zip(rates, HISTORY)]
    rng = Random(SEED)  # common random stream restarted for each design world
    paired = []
    for _ in range(REPEATS):
        g = rng.randrange(len(rates))
        k = sum(rng.random() < rates[g] for _ in range(PILOT))
        paired.append(options[g][k])
    world = {}
    for col, name in enumerate(("broad", "matched"), start=1):
        delta = [row[col] - row[0] for row in paired]
        average, sd = mean(delta), stdev(delta)
        se = sd / sqrt(REPEATS)
        world[name] = {
            "simulation": {
                "mean_regret_difference": average,
                "standard_deviation": sd,
                "median": median(delta),
                "mcse": se,
                "mc_interval_95": [average - 1.96 * se, average + 1.96 * se],
                "less_equal_more_counts": [
                    sum(x < 0 for x in delta), sum(x == 0 for x in delta), sum(x > 0 for x in delta)
                ],
            },
            "enumeration": finite_population(options, rates, col),
        }
    return world


def capstone(h, m):
    """Three paid buyers in fifty; 200 next eligible buyers; zero current stock."""
    center = 3 / h
    alpha, beta = 4 + m * center, 48 + m * (1 - center)
    pmf = predictive(200, alpha, beta)
    value = order_values(pmf)[24]
    expected = fsum(k * mass for k, mass in enumerate(pmf))
    assert isclose(expected, 200 * alpha / (alpha + beta), abs_tol=1e-10)
    return {"h": h, "m": m, "mean_buyers": expected, "value_order24": value,
            "order": 24 if value > 0 else 0}


PRIORS = {"uniform Beta(1,1)": (1, 1), "Jeffreys Beta(0.5,0.5)": (0.5, 0.5), "Beta(1,9), mean 10%": (1, 9)}


@lru_cache(maxsize=None)
def prior_order(k, a0, b0, center, weight):
    """Order chosen after a pilot of k paid in PILOT, starting from Beta(a0, b0)."""
    alpha = a0 + k + weight * center
    beta = b0 + PILOT - k + weight * (1 - center)
    return choose(order_values(predictive(FUTURE, alpha, beta)), 12)


def plug_in_order(k):
    """Treat the pilot rate k/n as the true buying rate (no prior)."""
    return choose(order_values(binomial(FUTURE, k / PILOT)), 12)


def expected_regret(rates, policy):
    """Exact expected regret over two equally likely groups and all 41 pilot counts."""
    total = 0.0
    for rate, center in zip(rates, HISTORY):
        true_values = order_values(binomial(FUTURE, rate))
        best = true_values[choose(true_values, 12)]
        for k, mass in enumerate(binomial(PILOT, rate)):
            total += mass / len(rates) * (best - true_values[policy(k, center)])
    return total


def prior_sensitivity():
    pooled = mean(HISTORY)
    out = {}
    for name, (a0, b0) in PRIORS.items():
        rows = {}
        for world, rates in WORLD_RATES.items():
            local = expected_regret(rates, lambda k, c: prior_order(k, a0, b0, 0, 0))
            rows[world] = {
                "pilot_only_regret": local,
                "pooled_change": expected_regret(rates, lambda k, c: prior_order(k, a0, b0, pooled, STRENGTH)) - local,
                "matched_change": expected_regret(rates, lambda k, c: prior_order(k, a0, b0, c, STRENGTH)) - local,
            }
        aligned, conflicting = rows["Aligned"]["matched_change"], rows["Conflicting"]["matched_change"]
        out[name] = {"prior": [a0, b0], "worlds": rows,
                     "aligned_fraction_needed": conflicting / (conflicting - aligned)}
    return out


def simple_rules():
    rules = {"plug_in_k_over_n": lambda k, c: plug_in_order(k),
             "always_order_minimum_12": lambda k, c: 12,
             "never_order": lambda k, c: 0}
    return {name: {world: expected_regret(rates, rule) for world, rates in WORLD_RATES.items()}
            for name, rule in rules.items()}


def conflict_check():
    """Section 5: probability of 3 or fewer paid in 50 if the borrowed rate were right."""
    rows = []
    for h in (10, 16, 17):
        rho = 3 / h
        rows.append({"h": h, "rho": rho,
                     "binomial_at_rho": fsum(binomial(50, rho)[:4]),
                     "history_only_prior_predictive": fsum(predictive(50, 1 + 5 * rho, 1 + 5 * (1 - rho))[:4])})
    return rows


LATER_RATES = (1, 0.9, 0.75, 0.5)


def later_buyers():
    """Section 5 example when people who see the shirt later are less keen than pre-order buyers.

    theta is the later buyers' rate as a share of the pilot's rate; the paper's model is theta = 1.
    break_even_theta is the theta at which ordering 24 is worth exactly zero.
    """
    rows = []
    for h, m in ((10, 0), (10, 5), (16, 5), (17, 5)):
        center = 3 / h
        pmf = predictive(200, 4 + m * center, 48 + m * (1 - center))
        values = {str(theta): order_values(thin(pmf, theta))[24] for theta in LATER_RATES}
        row = {"h": h, "m": m, "value_order24": values}
        if values["1"] > 0:  # the value rises with theta, so bisect for the break-even point
            low, high = 0.0, 1.0
            for _ in range(45):
                mid = (low + high) / 2
                if order_values(thin(pmf, mid))[24] < 0:
                    low = mid
                else:
                    high = mid
            row["break_even_theta"] = high
        rows.append(row)
    return {"model": "later buyers buy at theta times the pilot's rate (binomial thinning of the 200-person forecast)",
            "rates": list(LATER_RATES), "rows": rows}


def value_with_paid(pmf, paid, q=MAX_UNITS):
    """Equation (6): the paid shirts come out of the same order of q."""
    return PRICE * fsum(min(paid + d, q) * mass for d, mass in enumerate(pmf)) - UNIT_COST * q


def bought_later(paid, h):
    """Section 5 forecast for 200 later people after `paid` of 50; h = None leaves the older shirt out."""
    m, center = (0, 0) if h is None else (5, 3 / h)
    return predictive(200, 1 + paid + m * center, 51 - paid + m * (1 - center))


def paid_shirts_in_order():
    rows = [{"paid": paid, "h": h, "value_order24": value_with_paid(bought_later(paid, h), paid)}
            for paid, hs in ((3, (None, 16, 17)), (2, (None, 11, 12))) for h in hs]
    low, high, pmf = 0.0, 1.0, bought_later(3, None)
    for _ in range(45):
        mid = (low + high) / 2
        low, high = (mid, high) if value_with_paid(thin(pmf, mid), 3) < 0 else (low, mid)
    return {"rows": rows, "break_even_theta_without_older_shirt": high,
            "expected_sold_of_24": {str(h): fsum(min(d, 24) * mass for d, mass in enumerate(bought_later(3, h))) for h in (16, 17)}}


def conflict_check_two_sided():
    """Evans and Moshonov (2006): chance of every count no more likely than 3 of 50, at h = 16 and m = 5."""
    pmf = predictive(50, 1 + 5 * 3 / 16, 1 + 5 * 13 / 16)
    return fsum(mass for mass in pmf if mass <= pmf[3])


def weight_sweep():
    """Figure 2: what a right match saves and a wrong match costs at each weight, for the three starting priors."""
    out = {}
    for name, (a0, b0) in PRIORS.items():
        base = {w: expected_regret(r, lambda k, c: prior_order(k, a0, b0, 0, 0)) for w, r in WORLD_RATES.items()}
        rows = []
        for m in (*range(1, 21), 9.75):
            change = {w: expected_regret(r, lambda k, c: prior_order(k, a0, b0, c, m)) - base[w] for w, r in WORLD_RATES.items()}
            right, wrong = change["Aligned"], change["Conflicting"]
            half = (wrong + change["Uninformative"]) / 2  # half of the wrong matches are only uninformative
            rows.append({"m": m, "right_match_saves": -right, "wrong_match_costs": wrong,
                         "share_that_must_match": wrong / (wrong - right),
                         "share_if_half_of_wrong_are_uninformative": half / (half - right)})
        out[name] = rows
    return out


def one_launch():
    """Section 7.3: how often one launch lands outside or inside the 80% range (50 people first, 200 later)."""
    ranges = []
    for k in range(51):
        total, low, high = 0.0, None, None
        for d, mass in enumerate(predictive(200, 1 + k, 51 - k)):
            total += mass
            if low is None and total >= 0.1 - 1e-12:
                low = d
            if high is None and total >= 0.9 - 1e-12:
                high = d
        ranges.append((low, high))

    def inside(rate, later):
        pmf = binomial(200, later)
        return fsum(mass * fsum(pmf[low:high + 1]) for mass, (low, high) in zip(binomial(50, rate), ranges))

    return [{"rate": p, "outside_if_model_right": 1 - inside(p, p), "inside_if_later_half_as_keen": inside(p, p / 2)}
            for p in (0.04, 0.06, 0.08, 0.10, 0.15, 0.20)]


def main():
    worlds = {name: analyze_world(rates) for name, rates in WORLD_RATES.items()}
    gains = {world: row["matched"]["enumeration"]["mean_regret_difference"]
             for world, row in worlds.items()}
    aligned_share = gains["Conflicting"] / (gains["Conflicting"] - gains["Aligned"])
    assert isclose(worlds["Aligned"]["broad"]["enumeration"]["mean_regret_difference"],
                   worlds["Conflicting"]["broad"]["enumeration"]["mean_regret_difference"])
    checks = [(8, 5), (10, 0), (10, 5), (15, 5), (16, 5), (17, 5), (20, 5),
              (24, 12.5), (25, 12.5), (25, 13), (30, 12.5), (30, 25), (40, 12.5)]
    results = {
        "design": {"seed": SEED, "repeats_per_world": REPEATS, "group_probability": 0.5,
                   "pilot_n": PILOT, "future_n": FUTURE, "weight": STRENGTH,
                   "historical_centers": HISTORY, "world_target_rates": WORLD_RATES,
                   "currency": "IDR", "price": PRICE, "unit_cost": UNIT_COST, "budget": MAX_UNITS * UNIT_COST,
                   "actions": "0 or any integer 12..24", "regret_difference": "historical policy minus local-only",
                   "mc_interval": "descriptive Monte Carlo mean +/- 1.96 sample SD / sqrt(640)",
                   "enumeration": "sum over two equally probable groups and 41 possible pilot counts"},
        "worlds": worlds,
        "exploratory_two_world_mixture": {
            "aligned_fraction_at_equal_expected_matched_and_local_regret": aligned_share,
            "definition": "aligned fraction; all other draws conflicting; no uninformative worlds",
        },
        "capstone_design": {"pilot_buyers": 3, "pilot_eligible": 50, "future_eligible": 200,
                            "historical_units": 3, "historical_eligible": "h (assumed)",
                            "actions": [0, 24], "weight_limit_for_this_pilot": 12.5,
                            "weights_above_limit": "mathematical sensitivity only"},
        "capstone": [capstone(h, m) for h, m in checks],
        "prior_sensitivity": prior_sensitivity(),
        "simple_rules": simple_rules(),
        "conflict_check": conflict_check(),
        "later_buyers": later_buyers(),
        "paid_shirts_in_order": paid_shirts_in_order(),
        "conflict_check_two_sided": conflict_check_two_sided(),
        "weight_sweep": weight_sweep(),
        "one_launch": one_launch(),
    }
    for row in results["later_buyers"]["rows"]:  # theta = 1 must reproduce the Section 5 example exactly
        same = next(c for c in results["capstone"] if (c["h"], c["m"]) == (row["h"], row["m"]))
        assert row["value_order24"]["1"] == same["value_order24"]
    uniform = results["prior_sensitivity"]["uniform Beta(1,1)"]["worlds"]
    for world, row in worlds.items():
        assert isclose(uniform[world]["matched_change"], row["matched"]["enumeration"]["mean_regret_difference"], abs_tol=1e-6)
        assert isclose(uniform[world]["pooled_change"], row["broad"]["enumeration"]["mean_regret_difference"], abs_tol=1e-6)
    out = Path(__file__).with_name("numerical_results.json")
    out.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
