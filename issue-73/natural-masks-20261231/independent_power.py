from fractions import Fraction as F
from math import comb, lcm


def power(n=450, delta=".10", q=".30", alpha=".025"):
    d, q, a = map(lambda x: F(str(x)), (delta, q, alpha))
    if not (abs(d) <= q <= 1 and 0 < a < 1):
        raise ValueError("invalid design")
    p, r = (q + d) / 2, (q - d) / 2
    z = lcm(p.denominator, r.denominator)
    u, v = int(z * p), int(z * r)
    total = 0
    for m in range(1, n + 1):
        tail = accepted = 0
        limit = (a.numerator << m) // a.denominator
        for w in range(m, -1, -1):
            c = comb(m, w)
            tail += c
            if tail > limit:
                break
            accepted += c * u**w * v ** (m - w)
        total += comb(n, m) * (z - u - v) ** (n - m) * accepted
    return F(total, z**n)


import json
from pathlib import Path
from math import isclose

z = json.loads((Path(__file__).resolve().parent / "power.json").read_bytes())
for q in [".20", ".30", ".40", ".50"]:
    p = power(q=q)
    print("Exact", q, float(p), float(max(0, 2 * p - 1)))
    assert isclose(
        float(p),
        next(
            x for x in z if x["difference"] == 0.1 and x["n"] == 450 and x["discordance"] == float(q)
        )["marginal"],
        abs_tol=1e-12,
    )
print(
    "effect sensitivity",
    [
        (r["difference"], round(r["marginal"], 4), round(r["joint_lower"], 4))
        for r in z
        if r["n"] == 450 and r["discordance"] == 0.3
    ],
)
