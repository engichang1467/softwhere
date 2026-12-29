from math import comb, fsum, prod
from random import Random


def guarded_reference(strata, harmed):
    sizes = (256, 128, 128)
    if type(strata) is not list or len(strata) != 3:
        raise ValueError("Invalid strata")

    for j, (group, size) in enumerate(zip(strata, sizes)):
        if type(group) is not list or len(group) != size:
            raise ValueError("Invalid photo count")
        minimum = -2 if j == 0 else -1
        if any(type(d) is not int or d not in range(minimum, 3)
               for d in group):
            raise ValueError("Invalid photo difference")

    values = [d for group in strata for d in group]
    n = len(values)
    improved = sum(d < 0 for d in values)
    worse = sum(d > 0 for d in values)

    if type(harmed) is not int or not worse <= harmed <= n - improved:
        raise ValueError("Inconsistent harm count")

    mixed = harmed - worse
    repairs = sum(max(-d, 0) for d in values) + mixed
    harms = sum(max(d, 0) for d in values) + mixed
    if repairs + harms > 112:
        raise ValueError("More changes than routed prompts")

    scale = 100 / (4 * n)
    rng = Random(42)
    draws = list(
        scale * sum(sum(rng.choices(g, k=len(g))) for g in strata)
        for _ in range(20_000)
    )

    import hashlib
    draw_hash=hashlib.sha256(','.join(str(round(v/scale)) for v in draws).encode()).hexdigest()
    draws.sort()
    def quantile(p):
        z = p * (len(draws) - 1)
        i = int(z)
        return draws[i] + (z - i) * (draws[i + 1] - draws[i])

    ci95 = (quantile(.025), quantile(.975))
    ci975 = (quantile(.0125), quantile(.9875))

    e_value = prod(1 - d / 2 for d in values)
    e_upper_pp = 50 * (1 - (.025 * e_value) ** (1 / n))

    return {
        "photos": n, "draw_hash":draw_hash,
        "offers": 4 * n,
        "delta_errors": sum(values),
        "delta_pp": scale * sum(values),
        "improved_photos": improved,
        "worse_photos": worse,
        "harmed_photos": harmed,
        "mixed_photos": mixed,
        "repairs": repairs,
        "harms": harms,
        "ci95_pp": ci95,
        "ci975_pp": ci975,
        "e_value": e_value,
        "e_upper975_pp": e_upper_pp,
        "zero_harm_upper975": (
            1 - .025 ** (1 / n) if harmed == 0 else None
        ),
        "numeric_pass": (
            improved >= 11
            and harmed == 0
            and ci975[1] < 0
            and e_value >= 40
        ),
    }


def planning_power(g, h, n=512):
    if not (0 <= g <= 1 and 0 <= h <= 1 and g + h <= 1):
        raise ValueError("Invalid event probabilities")
    return fsum(
        comb(n, k) * g**k * (1 - g - h)**(n - k)
        for k in range(11, n + 1)
    )
