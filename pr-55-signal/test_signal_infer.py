"""Offline counterexamples for the PR55 saved-probe diagnostic."""

import json

import numpy as np
import pytest

from signal_infer import infer


def _probe(ok, robust, gain):
    """Artificial spaced layouts with a diagonal move and up to three new suffix sites."""
    n = len(ok)
    centers = (37*np.arange(2, 34, 4)[:, None] + np.arange(2, 35, 4)).ravel()
    sites = np.tile(centers, (n, 3, 1)).astype(np.int32)
    step = np.arange(n, dtype=np.int32) % 72
    for i in np.flatnonzero(ok):
        t = step[i]
        sites[i, 1:, t] += 38
        sites[i, 2, t+1:t+4] += 37
    return dict(ok=np.array(ok, bool), robust=np.array(robust, bool),
                gain=np.asarray(gain, np.float64), step=step, sites=sites)


def _example():
    above = np.nextafter(1.e-6, np.inf)
    gain = [[-.01, .02], [.01, -.02], [.01, .02], [1.e-6, above],
            [above, -1.e-6], [-.01, -.01], [.01, -.01], [0., 0.]]
    p = _probe([1]*7+[0], [1, 1, 0, 0, 0, 0, 1, 0], gain)
    changes = np.array([[-1, 2], [1, -2], [0, -1], [1, 0], [-1, 1], [0, 2], [1, -1], [0, 0]], np.int16)
    targets = np.array([6, 7, 8, 9, 10, 11, 5, 12])
    return p, changes, targets, ["sensitive_scene"]*8


def test_exact_coverage_policies_thresholds_and_all_attempt_denominator():
    p, d, t, s = _example()
    out = infer(p, d, t, s, draws=13)
    # Row 6 is a noncrowded robust reversal. Row 7 is excluded but its
    # 12 crowded components remain in the denominator for BOTH scopes.
    expected = {
        "ok": {
            "E_sign_E": (0, 3), "E_sign_R": (0, 3), "E_always": (0, 6), "E_spatial": (2, 2),
            "R_sign_E": (-2, 3), "R_sign_R": (1, 3), "R_always": (2, 6), "R_spatial": (5, 3),
            "E_sign_R-E_sign_E": (0, 0), "R_sign_R-R_sign_E": (3, 0),
            "R_sign_R-E_sign_E": (1, 0), "R_spatial-R_sign_R": (4, 0),
        },
        "robust": {
            "E_sign_E": (1, 1), "E_sign_R": (-1, 1), "E_always": (0, 2), "E_spatial": (1, 1),
            "R_sign_E": (-2, 1), "R_sign_R": (2, 1), "R_always": (0, 2), "R_spatial": (2, 1),
            "E_sign_R-E_sign_E": (-2, 0), "R_sign_R-R_sign_E": (4, 0),
            "R_sign_R-E_sign_E": (1, 0), "R_spatial-R_sign_R": (0, 0),
        },
    }
    assert set(out) == set(expected)
    for scope, policies in expected.items():
        assert set(out[scope]) == set(policies)
        for key, (net, selected) in policies.items():
            pp = 100 * net / 63
            assert out[scope][key] == dict(net=net, selected=selected, estimate=pp, lower=pp, upper=pp)
    payload = json.dumps(out, allow_nan=False)
    assert "sensitive_scene" not in payload and "sites" not in payload


def test_signed_selected_difference_and_only_confirmed_reversals():
    p, d, t, s = _example()
    p["gain"][5] = [.01, -.02]  # Strong reversal lacking the independent confirmation flag.
    out = infer(p, d, t, s, draws=2)
    assert out["ok"]["R_sign_R-E_sign_E"]["selected"] == -1
    assert out["ok"]["R_sign_R-R_sign_E"]["net"] == 1
    assert out["robust"]["R_sign_R-R_sign_E"]["net"] == 4
    p["robust"][:] = False
    assert all(all(x == 0 for x in row.values()) for row in infer(p, d, t, s, draws=3)["robust"].values())


def _manual(p, changes, targets, scope, policy):
    # No production masks or vectorized policy arithmetic. Preserve whole
    # recipients when applying a scene's common multiplicity.
    values = []
    for i, target in enumerate(targets):
        if target < 6 or not p[scope][i]:
            values.append(0)
            continue
        key, rule = policy.split("_", 1)
        delta = int(changes[i, int(key == "R")])
        take = {"always": True, "spatial": delta > 0,
                "sign_E": p["gain"][i, 0] > 1e-6, "sign_R": p["gain"][i, 1] > 1e-6}
        values.append(delta if take[rule] else 0)
    return np.array(values)


@pytest.mark.parametrize("seed", [42, 9])
def test_shared_draws_across_method_scope_and_contrast(seed):
    p, d, t, _ = _example()
    # Scene z has two individually noncrowded rows whose target counts sum
    # above six. Scene h contains two crowded rows with different effects.
    for k, v in p.items():
        p[k] = np.concatenate([v, v[6:7]])
    t = np.append(t, 4)
    d = np.vstack((d, d[6]))
    s = np.array(["h", "c", "a", "k", "h", "d", "z", "b", "z"])
    draws = 301
    out = infer(p, d, t, s, draws, seed)
    groups = sorted(set(s))
    choices = np.random.Generator(np.random.PCG64(seed)).integers(len(groups), size=(draws, len(groups)))
    # Re-expand the sampled groups into the multiplicities of their images.
    multiplicity = np.array([[list(row).count(groups.index(label)) for label in s] for row in choices])
    assert np.array_equal(multiplicity[:, 0], multiplicity[:, 4])
    n = multiplicity @ np.where(t >= 6, t, 0)
    assert n.min() > 0 and np.ptp(n) > 0
    for scope in ("ok", "robust"):
        for key, row in out[scope].items():
            parts = key.split("-")
            values = _manual(p, d, t, scope, parts[0])
            if len(parts) == 2:
                values -= _manual(p, d, t, scope, parts[1])
            samples = (100 * (multiplicity @ values)) / n
            assert row["net"] == int(values.sum())
            assert row["estimate"] == pytest.approx(100 * values.sum() / 63)
            np.testing.assert_allclose([row["lower"], row["upper"]], np.percentile(samples, [2.5, 97.5]),
                                       rtol=0, atol=1e-13)
    order = [1, 8, 3, 5, 2, 0, 4, 7, 6]
    assert out == infer({k: v[order] for k, v in p.items()}, d[order], t[order], s[order], draws, seed)
    assert out == infer(p, d, t, s, draws, seed)


def test_full_synthetic_panel_no_eligible_rows_and_last_step():
    n = 2019
    t = np.zeros(n, np.int64)
    t[:810], t[:389] = 10, 11
    s = [str(i % 2010) for i in range(n)]
    ok = np.zeros(n, bool)
    g = np.zeros((n, 2))
    d = np.zeros((n, 2), int)
    out = infer(_probe(ok, ok, g), d, t, s, draws=7)
    assert all(row == dict(net=0, selected=0, estimate=0., lower=0., upper=0.)
               for scope in out.values() for row in scope.values())
    ok[71] = True
    g[71] = [.02, .02]
    d[71] = 1
    p = _probe(ok, np.zeros(n, bool), g)
    assert np.array_equal(p["sites"][71, 1], p["sites"][71, 2])
    out = infer(p, d, t, s, draws=7)
    assert out["ok"]["R_sign_R"]["estimate"] == 100/8489
    assert out["ok"]["R_sign_R-E_sign_E"]["net"] == 0
    with pytest.raises(ValueError, match="population"):
        infer({k: v[:810] for k, v in p.items()}, d[:810], t[:810], s[:810], draws=1)
    t[0] += 1
    with pytest.raises(ValueError, match="population"):
        infer(p, d, t, s, draws=1)


def test_reject_partly_truncated_panel_with_one_crowded_image_missing():
    # Both the scene count and crowded population may change on truncation.
    n = 2018
    targets = np.zeros(n, dtype=np.int64)
    targets[:809] = 10
    probe = _probe([False]*n, [False]*n, np.zeros((n, 2)))
    with pytest.raises(ValueError, match="population"):
        infer(probe, np.zeros((n, 2), int), targets, [str(i % 2009) for i in range(n)], draws=3)


@pytest.mark.parametrize("case", [
    "invalid_step", "negative_site", "crowd_free", "wrong_dtype", "skip_gain", "skip_change",
    "skip_layout", "swap", "prefix", "neighbor", "duplicate", "d2", "sign", "margin", "order_only",
    "bad_change", "identical_sets", "too_many", "nan", "support", "shape", "scene", "blank",
    "draws", "seed", "flag", "robust_skip", "empty_draw",
])
def test_fails_closed(case):
    p, d, t, s = _example()
    opts = dict(draws=3)
    if case == "invalid_step":
        p["step"][7] = 72
    elif case == "negative_site":
        p["sites"][7, 0, 0] = -1
    elif case == "crowd_free":
        t[:] = 5
    elif case == "wrong_dtype":
        p["gain"] = p["gain"].astype(np.float32)
    elif case == "skip_gain":
        p["gain"][7, 0] = 1.
    elif case == "skip_change":
        d[7, 0] = -1
    elif case == "skip_layout":
        p["sites"][7, 2, 9] += 1
    elif case == "swap":
        p["sites"][0, 1, 1] += 1
    elif case == "prefix":
        p["sites"][4, 2, 0] += 1
    elif case == "neighbor":
        p["sites"][0, 1:, 0] += 1
    elif case == "duplicate":
        p["sites"][0, 2, 9] = p["sites"][0, 2, 10]
    elif case == "d2":
        p["sites"][0, 2, 9] = p["sites"][0, 2, 10] + 38
    elif case == "sign":
        p["gain"][0] = [.01, .02]
    elif case == "margin":
        p["gain"][0] = [-1.e-4, .02]
    elif case == "order_only":
        p["sites"][0, 2] = p["sites"][0, 1]
        p["sites"][0, 2, [1, 2]] = p["sites"][0, 2, [2, 1]]
        d[0, 1] = d[0, 0]
    elif case == "bad_change":
        d[2, 0] = 2
    elif case == "identical_sets":
        p["sites"][2, 2] = p["sites"][2, 1]
    elif case == "too_many":
        t[0] = 2
    elif case == "nan":
        p["gain"][0, 0] = np.nan
    elif case == "support":
        t[0] = -1
    elif case == "shape":
        d = d.T
    elif case == "scene":
        s.pop()
    elif case == "blank":
        s[2] = ""
    elif case == "draws":
        opts["draws"] = False
    elif case == "seed":
        opts["seed"] = -1
    elif case == "flag":
        p["ok"] = p["ok"].astype(int)
    elif case == "robust_skip":
        p["robust"][7] = True
    elif case == "empty_draw":
        s = ["one"]*7+["two"]
        t[-1] = 0
        opts["draws"] = 100
    with pytest.raises(ValueError):
        infer(p, d, t, s, **opts)
