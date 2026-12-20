"""Exhaust finite simultaneous assignments and corrupt a proposed solution."""
from fractions import Fraction as F
from itertools import product

import numpy as np
import pytest

import cap_analyze as ca
from test_routing_analyze import toy


@pytest.mark.parametrize("index", range(6))
def test_check_by_enumerating_every_arm_for_every_unit(index):
    panels = tuple(toy(17*index+x, 3, 5) for x in (0, 1))
    nr, na = panels[0]["hits"].shape
    assert (nr, na) == (4, 5)
    # The same constant route must be feasible in both panels.
    floors = tuple(int(b["hits"][:, index % na].sum()) for b in panels)
    ref = (F(100, 7), F(112, 5))
    feasible = []
    for choices in product(range(na), repeat=nr):
        v = np.array(choices)
        if all(b["hits"][np.arange(nr), v].sum() >= floor
               for b, floor in zip(panels, floors, strict=True)):
            feasible.append(min(ca.exact(b, v)-r for b,r in zip(panels, ref, strict=True)))
    view, trace = ca.compare(panels, ref, floors)
    assert len(view["rows"]) == len(trace) == 9
    assert all(sum(t["uses"]) == nr and t["w"] == k for k,t in enumerate(trace))
    assert view["rows"][view["best"]]["attained"] <= float(max(feasible))
    assert view["rows"][view["tight"]]["ceiling"] >= float(max(feasible))
    assert all(r["hits0"] >= floors[0] and r["hits1"] >= floors[1] for r in view["rows"])


def test_changed_cost_is_rejected(monkeypatch):
    original = ca.solve

    def wrong(*args):
        cost, route = original(*args)
        return cost+1, route

    monkeypatch.setattr(ca, "solve", wrong)
    with pytest.raises(ValueError):
        ca.compare((toy(0, 3, 5), toy(1, 3, 5)), (F(20), F(21)), (1, 1))
