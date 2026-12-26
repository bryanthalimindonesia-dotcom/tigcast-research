"""Checks the reading, the counting and the maths on a small made-up shop where the answers are known."""
import os
import tempfile

import numpy as np

import benchmark as b

# Tigcast's own example: 5 of 50 paid, 200 more people. The site says 23.1 buyers, 11 to 36.
table = b.models(50, 200)["Tigcast today, Beta(1, 1)"]
s = b.score(table, np.array([5]), np.array([20]))
assert round(float(s["average"][5]), 1) == 23.1 and (s["low"][5], s["high"][5]) == (11, 36) and s["order"][0] and s["earned"][0] == 600_000
assert not b.score(table, np.array([3]), np.array([20]))["order"][0], "3 of 50: hold off, as in the paper"
assert abs(s["risk"][0] - table[5, :16].sum()) < 1e-12, "24 shirts at these prices lose money below 16 buyers"
# The site's answer for the same example counts the 5 paid shirts inside the 24: Rp895,838 on average, 8% chance of a loss.
p = b.planner(table, np.array([5, 3, 2]), np.array([20, 5, 50]))
assert p["order"].tolist() == [24, 24, 0] and round(float(p["promised"][0])) == 895_838 and round(float(p["risk"][0]), 2) == 0.08 and round(float(p["promised"][1])) == 144_674
assert p["earned"].tolist() == [1_200_000, -1_200_000, 0]
assert np.allclose(b.binomial(np.array([0, 0.1]), 200).sum(1), 1) and b.binomial(np.array([0.0]), 200)[0, 0] == 1

# Two products. The times are shuffled in the file, one person clicks twice, one buys without a click.
lines, buys = [], []
for product, first in ((214500001, "2014-05-10"), (1178800002, "2014-04-02")):
    for person in range(300):
        session = person + 1 + (1000 if product > 10**9 else 0)
        time = np.datetime64(first + "T08:00:00.000") + np.timedelta64(person, "m")
        lines.append(f"{session},{time}Z,{product},0")
        if person == 7:
            lines.append(f"{session},{time + np.timedelta64(5, 's')}Z,{product},S")
        if person in (3, 7, 60, 249, 250):
            buys.append(f"{session},{time}Z,{product},1000,{2 if person == 3 else 1}")
buys.append("99999,2014-05-11T00:00:00.000Z,214500001,0,0")
np.random.default_rng(1).shuffle(lines)
with tempfile.TemporaryDirectory() as folder:
    clicks_path, buys_path = os.path.join(folder, "clicks.dat"), os.path.join(folder, "buys.dat")
    with open(clicks_path, "w", newline="\n") as file:
        file.write("\n".join(lines))
    with open(buys_path, "w", newline="\n") as file:
        file.write("\n".join(buys) + "\n")
    for chunk in (1 << 24, 97):
        parts = list(b.read_columns(clicks_path, chunk))
        assert sum(len(part[0]) for part in parts) == 602 and int(max(part[2].max() for part in parts)) == 1178800002
    index, time, paid, facts = b.load(clicks_path, buys_path)
assert facts["sessions"] == 600 and facts["session and product pairs"] == 600 and facts["buyers with a click on that product"] == 10 and facts["buyers without one"] == 1, facts
g = b.groups(index, time, paid, 50, 200)
assert list(g["k"]) == [2, 2] and list(g["D"]) == [2, 2], (g["k"], g["D"])
assert str(g["first"][0]) == "2014-05-10T08:00:00.000"
assert g["steps"].tolist() == [[2, 1, 0, 0, 1]] * 2, g["steps"]

# Many made-up products whose rates follow Beta(2, 48): the start is found again, and the range is right as often as it says.
random = np.random.default_rng(2)
rate = random.beta(2, 48, 60_000)
k, later = random.binomial(50, rate), random.binomial(200, rate)
start = b.learn_start(k, 50)
assert abs(start[0] / 2 - 1) < 0.08 and abs(start[1] / 48 - 1) < 0.08, start
assert b.learn_discount(k, later, 50, 200, start) >= 0.95
right = b.score(b.models(50, 200, start, 1.0)["Learned start"], k, later)
assert abs(right["inside"].mean() - right["expects"].mean()) < 0.006 and right["expects"].mean() >= 0.8 and abs(right["mean"].mean() / later.mean() - 1) < 0.02, (right["inside"].mean(), right["expects"].mean())
assert b.keenness(np.array([10, 10]), np.array([20, 20]), 50, 200, np.array([1, 2])) == [0.5, [0.5, 0.5]], "half as keen"
m = b.mixed(np.array([10, 0]), np.array([0, 30]), 50, 200, b.models(50, 200))
assert set(m) == set(b.models(50, 200)) and all(5 <= row["real average"] <= 20 for row in m.values()), "nobody is lost when people are mixed"
model = {"inside": 0.84, "expects inside": 0.85, "predicted average": 10.5, "real average": 10.0, "rps": 4.0}
assert b.decide({"new, earlier": {"models": {b.TODAY: model, "other": {**model, "rps": 3.0}}}, "new, later": {"models": {b.TODAY: model}}})["keep today's model"]
off = {**model, "predicted average": 11.5}
assert b.decide({"new, earlier": {"models": {b.TODAY: model, "other": {**model, "rps": 3.0}}}, "new, later": {"models": {b.TODAY: off}}})["candidate"] == "other"
print("PASS reading, counting, Tigcast's own example, and a made-up shop where the answer is known.")
