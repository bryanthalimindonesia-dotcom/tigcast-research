"""Do the first people who see a product tell you what the next people do?

Reads the RecSys Challenge 2015 files and follows PROTOCOL.md. One session counts as one person.
Usage: python benchmark.py --clicks yoochoose-clicks.dat --buys yoochoose-buys.dat --out RESULTS.json
Needs numpy and scipy. Writes totals only: no session, product or price leaves the source files.
"""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import betaln, gammaln

PRICE, COST, MINIMUM, MOST = 150_000, 100_000, 24, 48
SIZES = [(50, 200), (100, 400)]
# Other sizes a seller could have, for the start and discount fitted on 50 and 200. Added after the first results.
OTHER_SIZES = [(20, 200), (25, 100), (50, 50), (50, 100), (50, 200), (50, 500), (50, 1000), (100, 200), (100, 400), (100, 1000), (200, 200), (200, 800), (500, 500), (500, 1000)]
NEW_FROM = np.datetime64("2014-05-01")
SEED = 20261226
TODAY = "Tigcast today, Beta(1, 1)"


def read_columns(path, chunk=1 << 24):
    """Yield (session, time, item) arrays. Lines look like 1,2014-04-07T10:51:09.277Z,214536502,0"""
    with open(path, "rb") as file:
        rest = b""
        while True:
            block = file.read(chunk)
            if not block and not rest:
                return
            text = rest + block
            if block:
                cut = text.rfind(b"\n") + 1
                text, rest = text[:cut], text[cut:]
            else:
                text, rest = text if text.endswith(b"\n") else text + b"\n", b""
            if not text:
                continue
            raw = np.frombuffer(text, np.uint8)
            ends = np.flatnonzero(raw == 10)
            starts = np.concatenate(([0], ends[:-1] + 1))
            commas = np.flatnonzero(raw == 44)
            first = np.searchsorted(commas, starts)
            one, two, three = commas[first], commas[first + 1], commas[first + 2]
            stamps = raw[one[:, None] + np.arange(1, 24)]
            times = stamps.copy().view("S23").ravel().astype("datetime64[ms]")
            yield numbers(raw, starts, one), times, numbers(raw, two + 1, three)


def numbers(raw, start, end):
    value, length = np.zeros(len(start), np.int64), end - start
    for place in range(int(length.max())):
        inside = place < length
        value[inside] = value[inside] * 10 + raw[start[inside] + place] - 48
    return value


def first_clicks(session, time, item):
    """Keep the first click of every session on every product."""
    order = np.lexsort((time, session, item))
    session, time, item = session[order], time[order], item[order]
    keep = np.concatenate(([True], (item[1:] != item[:-1]) | (session[1:] != session[:-1])))
    return session[keep], time[keep], item[keep]


def load(clicks, buys):
    rows, parts = 0, []
    for session, time, item in read_columns(clicks):
        rows += len(session)
        parts.append(first_clicks(session.astype(np.int32), time, item.astype(np.int32)))
    session, time, item = (np.concatenate([part[i] for part in parts]) for i in range(3))
    del parts
    session, time, item = first_clicks(session, time, item)
    bought = [np.concatenate(column) for column in zip(*[(part[0], part[2]) for part in read_columns(buys)])]
    starts = np.flatnonzero(np.concatenate(([True], item[1:] != item[:-1])))
    products = item[starts].astype(np.int64)
    index = np.repeat(np.arange(len(starts), dtype=np.int32), np.diff(np.append(starts, len(item))))
    del item
    known = np.isin(bought[1], products)
    pairs = np.unique(bought[0][known] * len(products) + np.searchsorted(products, bought[1][known]))
    place = np.searchsorted(pairs, session.astype(np.int64) * len(products) + index)
    paid = pairs[np.minimum(place, len(pairs) - 1)] == session.astype(np.int64) * len(products) + index
    del place
    facts = {"clicks": rows, "sessions": int(len(np.unique(session))), "products": int(len(products)), "buy rows": int(len(bought[0])),
             "buyers with a click on that product": int(paid.sum()), "buyers without one": int(len(pairs) + (~known).sum() - paid.sum()), "session and product pairs": int(len(index))}
    # People in the order in which they first saw the product.
    order = np.lexsort((session, time, index))
    return index[order], time[order], paid[order], facts


def groups(index, time, paid, n, more):
    """k of the first n and D of the next `more`, for every product that enough people saw."""
    start = np.flatnonzero(np.concatenate(([True], index[1:] != index[:-1])))
    size = np.diff(np.append(start, len(index)))
    start = start[size >= n + more]
    total = np.concatenate(([0], np.cumsum(paid)))
    k = total[start + n] - total[start]
    later = total[start + n + more] - total[start + n]
    places = start[:, None] + np.arange(0, n + more + 1, n)
    return {"k": k, "D": later, "steps": np.diff(total[places], axis=1), "first": time[start], "nth": time[start + n - 1], "last": time[start + n + more - 1]}


def beta_binomial(a, b, more):
    d = np.arange(more + 1)
    a, b = np.atleast_1d(a)[:, None], np.atleast_1d(b)[:, None]
    logs = gammaln(more + 1) - gammaln(d + 1) - gammaln(more - d + 1) + betaln(a + d, b + more - d) - betaln(a, b)
    table = np.exp(logs)
    return table / table.sum(1, keepdims=True)


def binomial(rate, more):
    d = np.arange(more + 1)
    rate = np.atleast_1d(rate)[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        logs = gammaln(more + 1) - gammaln(d + 1) - gammaln(more - d + 1) + np.where(d > 0, d * np.log(rate), 0) + np.where(d < more, (more - d) * np.log1p(-rate), 0)
    return np.exp(logs)


def learn_start(k, n):
    counts = np.bincount(k, minlength=n + 1)

    def loss(x):
        a, b = np.exp(x)
        y = np.arange(n + 1)
        return -(counts * (gammaln(n + 1) - gammaln(y + 1) - gammaln(n - y + 1) + betaln(a + y, b + n - y) - betaln(a, b))).sum()

    best = min((minimize(loss, start, method="Nelder-Mead", options={"xatol": 1e-6, "fatol": 1e-8, "maxiter": 5000}) for start in ([0, 2], [-1, 3], [1, 4])), key=lambda r: r.fun)
    return [float(value) for value in np.exp(best.x)]


def learn_discount(k, later, n, more, start):
    grid = np.round(np.arange(0.01, 1.0001, 0.01), 2)
    y = np.arange(n + 1)
    table = [np.log(beta_binomial(start[0] + share * y, start[1] + share * (n - y), more))[k, later].sum() for share in grid]
    return float(grid[int(np.argmax(table))])


def models(n, more, start=None, share=None):
    y = np.arange(n + 1)
    out = {
        TODAY: beta_binomial(1 + y, 1 + n - y, more),
        "Beta(0.5, 0.5)": beta_binomial(0.5 + y, 0.5 + n - y, more),
        "Beta(1, 9)": beta_binomial(1 + y, 9 + n - y, more),
        "Plug-in k/n": binomial(y / n, more),
    }
    if start:
        out["Learned start"] = beta_binomial(start[0] + y, start[1] + n - y, more)
        out["Learned start, discounted"] = beta_binomial(start[0] + share * y, start[1] + share * (n - y), more)
    return out


def score(table, k, later):
    d = np.arange(table.shape[1])
    cumulative = np.cumsum(table, 1)
    low, high = (cumulative >= 0.1 - 1e-12).argmax(1), (cumulative >= 0.9 - 1e-12).argmax(1)
    mean = table @ d
    rps = ((cumulative[k] - (later[:, None] <= d)) ** 2).sum(1)
    sold = np.minimum(d, MINIMUM)
    order = PRICE * (table @ sold) - COST * MINIMUM > 0
    earned = np.where(order[k], PRICE * np.minimum(later, MINIMUM) - COST * MINIMUM, 0)
    expects = cumulative[np.arange(len(low)), high] - np.where(low > 0, cumulative[np.arange(len(low)), low - 1], 0)
    risk = table[:, PRICE * sold < COST * MINIMUM].sum(1)
    return {"expects": expects[k], "risk": risk[k], "inside": (later >= low[k]) & (later <= high[k]), "below": later < low[k], "above": later > high[k], "mean": mean[k], "rps": rps, "order": order[k], "earned": earned, "low": low, "high": high, "average": mean}


def mixed(k, later, n, more, tables):
    """The same products with their n + N people in random order, so that the model's one assumption is true. Added after the first results."""
    both = k + later
    k = np.random.default_rng(SEED).hypergeometric(both, n + more - both, n)
    out = {}
    for model, table in tables.items():
        s = score(table, k, both - k)
        out[model] = {"inside": round(float(s["inside"].mean()), 4), "expects inside": round(float(s["expects"].mean()), 4), "predicted average": round(float(s["mean"].mean()), 3), "real average": round(float((both - k).mean()), 3)}
    return out


def planner(table, k, later):
    """The website's own answer: the k shirts already paid for are part of the order, 24 to 48 shirts or none."""
    d, quantities = np.arange(table.shape[1]), np.arange(MINIMUM, MOST + 1)
    choice, promised, risk = [], [], []
    for paid, row in enumerate(table):
        sold = np.minimum(quantities[:, None], paid + d)
        value = PRICE * (sold @ row) - COST * quantities
        best = int(value.argmax())
        choice.append(quantities[best] if value[best] > 1e-6 else 0)
        promised.append(max(value[best], 0))
        risk.append(row[PRICE * sold[best] < COST * quantities[best]].sum() if value[best] > 1e-6 else 0)
    choice, promised, risk = (np.array(values)[k] for values in (choice, promised, risk))
    earned = np.where(choice > 0, PRICE * np.minimum(choice, k + later) - COST * choice, 0)
    return {"order": choice, "promised": promised, "risk": risk, "earned": earned}


def planner_summary(p, day):
    on = p["order"] > 0
    return {"orders": int(on.sum()), "promised chance of a loss": round(float(p["risk"][on].mean()), 4), "really lost": round(float((p["earned"][on] < 0).mean()), 4), "really lost, 95% interval": bootstrap((p["earned"][on] < 0).astype(float), day[on]),
            "promised per order": round(float(p["promised"][on].mean())), "earned per order": round(float(p["earned"][on].mean())), "earned per product": round(float(p["earned"].mean()))}


def summary(s, later):
    return {"products": int(len(later)), "inside": round(float(s["inside"].mean()), 4), "expects inside": round(float(s["expects"].mean()), 4), "below": round(float(s["below"].mean()), 4), "above": round(float(s["above"].mean()), 4),
            "predicted average": round(float(s["mean"].mean()), 3), "real average": round(float(later.mean()), 3), "rps": round(float(s["rps"].mean()), 4),
            "orders": int(s["order"].sum()), "earned per product": round(float(s["earned"].mean())), "earned per order": round(float(s["earned"][s["order"]].mean())) if s["order"].any() else None}


def bootstrap(difference, day, repeats=1000):
    """95% interval for a mean, drawing whole launch days."""
    names, where = np.unique(day, return_inverse=True)
    total, count = np.bincount(where, difference), np.bincount(where)
    pick = np.random.default_rng(SEED).integers(0, len(names), (repeats, len(names)))
    return [round(float(value), 4) for value in np.percentile(total[pick].sum(1) / count[pick].sum(1), [2.5, 97.5])]


def keenness(k, later, n, more, day, repeats=1000):
    """The later people's buying rate as a share of the first group's, theta in the paper, with its 95% interval. Added after the first results."""
    names, where = np.unique(day, return_inverse=True)
    first, second = np.bincount(where, k), np.bincount(where, later)
    pick = np.random.default_rng(SEED).integers(0, len(names), (repeats, len(names)))
    ratio = (second[pick].sum(1) / more) / (first[pick].sum(1) / n)
    return [round(float((later.mean() / more) / (k.mean() / n)), 4), [round(float(value), 4) for value in np.percentile(ratio, [2.5, 97.5])]]


def study(index, time, paid, n, more):
    everything = groups(index, time, paid, n, more)
    new = everything["first"] >= NEW_FROM
    g = {name: value[new] for name, value in everything.items()}
    split = np.sort(g["first"])[len(g["first"]) // 2].astype("datetime64[D]")
    earlier, later = g["last"] < split, g["first"] >= split
    start = learn_start(g["k"][earlier], n)
    share = learn_discount(g["k"][earlier], g["D"][earlier], n, more, start)
    tables = models(n, more, start, share)
    sets = {"new, earlier": (g, earlier), "new, later": (g, later), "new, all": (g, np.ones(len(g["k"]), bool)), "every product": (everything, np.ones(len(everything["k"]), bool))}
    out = {"n": n, "N": more, "split date": str(split), "straddling products left out": int((~earlier & ~later).sum()), "learned start": [round(value, 4) for value in start], "discount": share,
           "median days to person n": round(float(np.median((g["nth"] - g["first"]) / np.timedelta64(1, "D"))), 2), "median days to person n + N": round(float(np.median((g["last"] - g["first"]) / np.timedelta64(1, "D"))), 2), "sets": {}}
    for name, (data, chosen) in sets.items():
        k, d, day = data["k"][chosen], data["D"][chosen], data["first"][chosen].astype("datetime64[D]")
        scored = {model: score(table, k, d) for model, table in tables.items()}
        base = scored[TODAY]
        out["sets"][name] = {"rate in first group": round(float(k.mean() / n), 5), "rate in second group": round(float(d.mean() / more), 5), "later rate as a share of the first": keenness(k, d, n, more, day), "models": {}}
        for model, s in scored.items():
            row = summary(s, d)
            row["inside, 95% interval"] = bootstrap(s["inside"].astype(float), day)
            on = s["order"]
            if on.any():
                row["promised chance of a loss"], row["really lost"] = round(float(s["risk"][on].mean()), 4), round(float((s["earned"][on] < 0).mean()), 4)
                row["really lost, 95% interval"] = bootstrap((s["earned"][on] < 0).astype(float), day[on])
            if model != TODAY:
                row["rps minus Tigcast today"] = round(float((s["rps"] - base["rps"]).mean()), 4)
                row["its 95% interval"] = bootstrap(s["rps"] - base["rps"], day)
                row["earned minus Tigcast today, per product"] = round(float((s["earned"] - base["earned"]).mean()))
                row["earned difference, 95% interval"] = [round(value) for value in bootstrap(s["earned"] - base["earned"], day)]
            out["sets"][name]["models"][model] = row
        plans = {model: planner(table, k, d) for model, table in tables.items()}
        out["sets"][name]["planner test"] = {model: planner_summary(plan, day) for model, plan in plans.items()}
        out["sets"][name]["planner test"]["earned with the discounted start minus today, per product"] = [round(float((plans["Learned start, discounted"]["earned"] - plans[TODAY]["earned"]).mean())), [round(value) for value in bootstrap(plans["Learned start, discounted"]["earned"] - plans[TODAY]["earned"], day)]]
        out["sets"][name]["rate by place in the queue"] = [round(float(value), 5) for value in data["steps"][chosen].mean(0) / n]
        always = PRICE * np.minimum(d, MINIMUM) - COST * MINIMUM
        out["sets"][name]["order test"] = {"always 24, per product": round(float(always.mean())), "never": 0, "with hindsight, per product": round(float(np.maximum(always, 0).mean())), "products where 24 paid off": int((always > 0).sum())}
        out["sets"][name]["by k"] = [{"k": int(value), "products": int((k == value).sum()), "real average": round(float(d[k == value].mean()), 2), "real 10 to 90%": [int(x) for x in np.percentile(d[k == value], [10, 90], method="inverted_cdf")], "24 with the paid ones inside really lost": round(float((PRICE * np.minimum(MINIMUM, value + d[k == value]) < COST * MINIMUM).mean()), 3),
                                      **{model: {"average": round(float(scored[model]["average"][value]), 2), "range": [int(scored[model]["low"][value]), int(scored[model]["high"][value])], "inside": round(float(scored[model]["inside"][k == value].mean()), 3), "24 loses": round(float(tables[model][value][PRICE * np.minimum(MINIMUM, value + np.arange(more + 1)) < COST * MINIMUM].sum()), 3)} for model in tables}}
                                     for value in range(n + 1) if (k == value).sum() >= 20]
    out["people mixed at random"] = mixed(g["k"][later], g["D"][later], n, more, tables)
    out["decision"] = decide(out["sets"])
    return out


def at_other_sizes(index, time, paid, fitted):
    """The planner's careful version as it is on the website, one fixed start and discount, on later products only."""
    rows = []
    for n, more in OTHER_SIZES:
        g = groups(index, time, paid, n, more)
        later = g["first"] >= np.datetime64(fitted["split date"])
        k, d = g["k"][later], g["D"][later]
        tables = models(n, more, fitted["learned start"], fitted["discount"])
        row = {"n": n, "N": more, "products": int(later.sum())}
        for name, model in (("today", TODAY), ("careful", "Learned start, discounted")):
            s, p = score(tables[model], k, d), planner(tables[model], k, d)
            on = p["order"] > 0
            row[name] = {"inside": round(float(s["inside"].mean()), 3), "expects inside": round(float(s["expects"].mean()), 3), "predicted over real": round(float(s["mean"].mean() / d.mean()), 3),
                         "promised chance of a loss": round(float(p["risk"][on].mean()), 3), "really lost": round(float((p["earned"][on] < 0).mean()), 3), "earned per product": round(float(p["earned"].mean()))}
        rows.append(row)
    return rows


def decide(sets):
    """The rule fixed in PROTOCOL.md: keep today's model, or name the prediction that did best on the earlier products."""
    today = sets["new, later"]["models"][TODAY]
    gap, ratio = today["inside"] - today["expects inside"], today["predicted average"] / today["real average"]
    keep = abs(gap) <= 0.05 and abs(ratio - 1) <= 0.1
    best = min(sets["new, earlier"]["models"].items(), key=lambda pair: pair[1]["rps"])[0]
    return {"inside minus expected": round(gap, 4), "predicted over real": round(ratio, 4), "keep today's model": keep, "candidate": None if keep else best}


def plain(results):
    """The main result in words, for whoever runs this."""
    s = results["studies"][0]
    models, orders = (s["sets"]["new, later"][name] for name in ("models", "planner test"))
    lines = [f"{models[TODAY]['products']} products. The first {s['n']} visitors, then the next {s['N']}.", f"Buyers among the next {s['N']}, on average: {models[TODAY]['real average']:.1f}"]
    for name, model in (("Tigcast today", TODAY), ("Careful", "Learned start, discounted")):
        m, o = models[model], orders[model]
        lines.append(f"{name}: guessed {m['predicted average']:.1f}. 80% range right for {m['inside']:.1%}, should be {m['expects inside']:.1%}. {o['orders']} orders, {o['really lost']:.0%} lost money, promised {o['promised chance of a loss']:.0%}.")
    return "\n".join(lines)


def main():
    arguments = argparse.ArgumentParser()
    for name in ("clicks", "buys", "out"):
        arguments.add_argument("--" + name, required=True)
    given = arguments.parse_args()
    index, time, paid, facts = load(given.clicks, given.buys)
    results = {"made": datetime.now(timezone.utc).strftime("%Y-%m-%d"), "source": "RecSys Challenge 2015, YOOCHOOSE", "first click": str(time.min()), "last click": str(time.max()), "files": facts, "studies": [study(index, time, paid, n, more) for n, more in SIZES]}
    results["other sizes"] = at_other_sizes(index, time, paid, results["studies"][0])
    published = Path(__file__).with_name("RESULTS.json")
    same = published.exists() and {**json.loads(published.read_text(encoding="utf-8")), "made": None} == {**json.loads(json.dumps(results)), "made": None}
    with open(given.out, "w", encoding="utf-8", newline="\n") as file:
        json.dump(results, file, indent=1)
    print(plain(results))
    print("The same as RESULTS.json in every number." if same else "Not the same as the RESULTS.json that was here.")
    print("wrote", given.out)


if __name__ == "__main__":
    main()
