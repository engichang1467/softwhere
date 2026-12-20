"""Synthetic choices only. No evaluation records or other analysis modules."""

from copy import deepcopy

import numpy as np
import pytest

from choice_verify import compute, verify


SPACED = np.array([37*y + x for y in range(0, 14, 2) for x in range(0, 37, 2)])
X, Y = 20*37 + 20, 20*37 + 21
U, V = np.divmod(np.arange(1369), 37)


def panel(steps=(19,)):
    t = np.array(steps, np.int32)
    n = len(t)
    orig = np.tile(SPACED[:72], (n, 1))
    orig[np.arange(n), t] = X
    return dict(step=t, orig=orig, alt=np.full(n, Y, np.int16),
                prefer=np.arange(n) % 2 == 0, crowd=np.arange(n) % 3 == 0)


def planted(rows):
    scores = np.full((len(rows), 4, 1369), -100., dtype=np.float32)
    for i, picks in enumerate(rows):
        for j, site in enumerate(picks):
            scores[i, j // 18, site] = 120 - j
    return scores


def walk(scores, prefix=()):
    """Independent synthetic oracle: exhaustively compare reachable sites."""
    available = np.ones(1369, dtype=bool)
    picks = []
    for j in range(72):
        free = np.flatnonzero(available)
        site = prefix[j] if j < len(prefix) else free[scores[j // 18, free].argmax()]
        assert available[site]
        picks.append(int(site))
        available &= (abs(U - U[site]) >= 2) | (abs(V - V[site]) >= 2)
    return np.array(picks)


def reference(D, S):
    """Use Python tuple sorting for absolute ranks and scan prefix distances."""
    n = len(S)
    A = np.array([walk(scores) for scores in S])
    T = dict(rank=np.zeros((n, 2), np.int16), oldrank=np.zeros((n, 2), np.int16),
             first=np.full((n, 2), -1, np.int8), pref=np.zeros(n, np.int8),
             forced=np.full((n, 2, 72), -1, np.int32))
    for i, t in enumerate(D["step"]):
        x, y = D["orig"][i, t], D["alt"][i]
        owner = S[i, t // 18]
        T["pref"][i] = np.sign(float(owner[y]) - float(owner[x]))
        for key, path in (("rank", A[i]), ("oldrank", D["orig"][i])):
            free = np.ones(1369, dtype=bool)
            for j, selected in enumerate(path[:t]):
                near = (abs(U - U[selected]) < 2) & (abs(V - V[selected]) < 2)
                if key == "rank":
                    for k, v in enumerate((x, y)):
                        if free[v] and near[v]:
                            T["first"][i, k] = j
                free &= ~near
            ids = sorted(np.flatnonzero(free).tolist(), key=lambda v: (-float(owner[v]), v))
            for k, v in enumerate((x, y)):
                if free[v]:
                    T[key][i, k] = ids.index(v) + 1
        if all(T["rank"][i]):
            for k, v in enumerate((x, y)):
                T["forced"][i, k] = walk(S[i], [*A[i, :t], v])
    return A, T


@pytest.mark.parametrize("ties", [False, True])
def test_random_scores_against_argmax_oracle_including_all_owner_boundaries(ties):
    D = panel([0, 1, 16, 17, 18, 19, 35, 36, 53, 54, 70, 71])
    rng = np.random.default_rng(55)
    shape = (len(D["step"]), 4, 1369)
    S = (rng.integers(-6, 7, size=shape).astype(np.float32)
         if ties else rng.standard_normal(shape, dtype=np.float32))
    A, T = reference(D, S)
    assert verify(D, S, A, T) is None
    expected = compute(D, S, A)
    assert set(expected) == set(T) == {"rank", "oldrank", "first", "pref", "forced"}
    for k in T:
        np.testing.assert_array_equal(expected[k], T[k])


def test_earliest_blocker_previous_self_and_only_one_eligible_disable_both_forces():
    D = panel([19]*6)
    A = D["orig"].copy()
    A[1, [0, 19]] = Y, SPACED[19]
    A[2, [0, 19]] = X - 1, Y
    A[3, 1] = Y + 1
    A[4, [0, 3, 19]] = X - 1, Y + 37, SPACED[19]
    A[5, [0, 19]] = X, SPACED[19]
    S = planted(A)
    S[1, 1, Y] = 140  # Earlier selection blocks even a high owner score.
    S[2, 1, X] = 145
    S[3, 1, Y] = 145
    T = compute(D, S, A)
    assert T["first"].tolist() == [[-1, -1], [0, 0], [0, -1], [-1, 1], [0, 3], [0, 0]]
    assert T["rank"][1:].tolist() == [[0, 0], [0, 1], [1, 0], [0, 0], [0, 0]]
    assert T["pref"].tolist() == [-1, 1, -1, 1, 0, 0]
    assert (T["oldrank"] > 0).all() and (T["forced"][1:] == -1).all()
    np.testing.assert_array_equal(T["forced"][0, 0], A[0])
    verify(D, S, A, reference(D, S)[1])


def test_oldrank_uses_fitted_scores_after_original_prefix():
    D = panel()
    A = D["orig"].copy()
    A[0, 0] = SPACED[95]
    S = planted(A)
    S[0, 1, SPACED[95]] = 200  # Blocked only by the new prefix.
    S[0, 1, Y] = 100.5
    T = compute(D, S, A)
    assert T["rank"].tolist() == [[1, 2]]
    assert T["oldrank"].tolist() == [[2, 3]]
    assert (T["forced"][0, :, :19] == A[0, :19]).all()
    np.testing.assert_array_equal(T["forced"][0, 0], A[0])


def test_force_does_not_consume_third_site_and_exclusion_crosses_maps():
    D = panel([16, 17])
    rows = np.tile(SPACED[:72], (2, 1))
    S = planted(rows)
    S[:, 0, X], S[:, 0, Y] = 80, 81
    S[:, 1, X - 1], S[:, 1, Y + 1] = 200, 190
    A, T = reference(D, S)
    assert (T["rank"] > 1).all()
    assert (T["forced"][0, :, 17] == A[0, 16]).all()
    assert T["forced"][:, :, 18].tolist() == [[Y + 1, X - 1], [Y + 1, X - 1]]
    assert verify(D, S, A, T) is None


@pytest.mark.parametrize("step", [0, 17, 18, 36, 55, 71])
def test_original_and_alternative_as_natural_winner_reproduce_suffix(step):
    D = panel([step, step])
    A = D["orig"].copy()
    A[1, step] = Y
    S = planted(A)
    T = compute(D, S, A)
    assert T["pref"].tolist() == [-1, 1]
    for i in (0, 1):
        assert T["rank"][i, i] == 1
        np.testing.assert_array_equal(T["forced"][i, i], A[i])
    assert verify(D, S, A, T) is None


def test_signed_zero_tie_lower_id_full_rank_range_and_corners():
    D = panel([0, 0])
    D["orig"][:, 0] = [1368, 1]
    D["orig"][1, 1] = SPACED[73]  # Keep the old direct exchange legal near the corner.
    D["alt"][:] = [1330, 0]
    S = np.zeros((2, 4, 1369), np.float32)
    S[:, :, ::2] = -0.
    A, T = reference(D, S)
    assert T["rank"].tolist() == [[1369, 1331], [2, 1]]
    assert T["pref"].tolist() == [0, 0]
    assert T["forced"][0, 0, 1] == 0
    np.testing.assert_array_equal(T["forced"][1, 1], A[1])
    verify(D, S, A, T)


def test_fp32_one_ulp_and_extremes_do_not_round_or_subtract():
    D = panel([0, 0, 0])
    S = planted(D["orig"])
    S[0, 0, Y] = np.nextafter(S[0, 0, X], np.float32(np.inf))
    S[1, 0, X], S[1, 0, Y] = np.finfo(np.float32).max, np.finfo(np.float32).min
    S[2, 0, X], S[2, 0, Y] = np.finfo(np.float32).min, np.finfo(np.float32).max
    with np.errstate(over="raise", invalid="raise"):
        A, T = reference(D, S)
        assert T["pref"].tolist() == [1, -1, 1]
        verify(D, S, A, T)


@pytest.mark.parametrize("key", ["rank", "oldrank", "first", "pref", "forced"])
def test_tampered_and_missing_fields(key):
    D = panel()
    S = planted(D["orig"])
    A, T = reference(D, S)
    bad = deepcopy(T)
    bad[key].flat[0] += 1
    with pytest.raises(ValueError, match=key):
        verify(D, S, A, bad)
    for value in (T[key].astype(np.float32), T[key].astype(bool), T[key][None],
                  np.ma.array(T[key]), T[key].tolist()):
        with pytest.raises(ValueError):
            verify(D, S, A, dict(T, **{key: value}))
    del T[key]
    with pytest.raises(ValueError):
        verify(D, S, A, T)


def test_geometry_preserving_corruption_in_actual_or_forced_sequences():
    D = panel()
    S = planted(D["orig"])
    A, T = reference(D, S)
    for j in (1, 18, 19, 51, 70):
        for k in (0, 1):
            bad = deepcopy(T)
            branch = bad["forced"][0, k]
            branch[[j, j + 1]] = branch[[j + 1, j]]
            with pytest.raises(ValueError, match="forced"):
                verify(D, S, A, bad)
        other = A.copy()
        other[0, [j, j + 1]] = other[0, [j + 1, j]]
        with pytest.raises(ValueError, match="greedy"):
            verify(D, S, other, T)


def test_reject_partial_or_replaced_sentinel_and_unknown_key():
    D = panel()
    A = D["orig"].copy()
    A[0, 0] = Y + 1
    S = planted(A)
    T = compute(D, S, A)
    assert T["rank"].tolist() == [[1, 0]] and (T["forced"] == -1).all()
    for fill in (0, 1):
        bad = deepcopy(T)
        bad["forced"][0, fill] = A[0]
        with pytest.raises(ValueError, match="forced"):
            verify(D, S, A, bad)
    with pytest.raises(ValueError) as info:
        verify(D, S, A, dict(T, SYNTHETIC_PRIVATE=1))
    assert "SYNTHETIC_PRIVATE" not in str(info.value)


def test_noncontiguous_readonly_inputs_no_aliases_and_flags_do_not_affect_scores():
    D = panel([0, 8, 14])
    A = np.asfortranarray(D["orig"])
    S = np.asfortranarray(planted(A))
    T = compute(D, S, A)
    arrays = [S, A, *D.values(), *T.values()]
    originals = [a.copy() for a in arrays]
    for a in arrays:
        a.flags.writeable = False
    verify(D, S, A, T)
    other = compute(dict(D, crowd=~D["crowd"], prefer=~D["prefer"]), S, A)
    for k in T:
        np.testing.assert_array_equal(other[k], T[k])
        assert not any(np.shares_memory(other[k], a) for a in arrays)
    for a, b in zip(arrays, originals, strict=True):
        np.testing.assert_array_equal(a, b)


@pytest.mark.parametrize("bad", [
    "missing", "pref_dtype", "crowd_shape", "negative_step", "past_end", "fractional_step",
    "same_site", "distance", "wrap", "suffix_conflict", "prefix_conflict",
    "bad_orig", "duplicate_orig", "wide_index", "nan", "inf", "precision",
    "short_scores", "actual_length", "bad_site", "duplicate", "masked", "empty",
])
def test_invalid_panel_and_fitted_inputs(bad):
    D = panel()
    A = D["orig"].copy()
    S = planted(A)
    T = compute(D, S, A)
    if bad == "missing":
        del D["alt"]
    elif bad == "pref_dtype":
        D["prefer"] = D["prefer"].astype(np.int8)
    elif bad == "crowd_shape":
        D["crowd"] = D["crowd"][:, None]
    elif bad == "negative_step":
        D["step"][0] = -1
    elif bad == "past_end":
        D["step"][0] = 72
    elif bad == "fractional_step":
        D["step"] = D["step"].astype(float)
    elif bad == "same_site":
        D["alt"][0] = X
    elif bad == "distance":
        D["alt"][0] = Y + 1
    elif bad == "wrap":
        D["orig"][0, 19] = 37*21 - 1
        D["alt"][0] = 37*21
    elif bad == "suffix_conflict":
        D["orig"][0, 71] = Y + 1
    elif bad == "prefix_conflict":
        D["orig"][0, 1] = Y + 1
    elif bad == "bad_orig":
        D["orig"][0, 0] = 1369
    elif bad == "duplicate_orig":
        D["orig"][0, 0] = D["orig"][0, 1]
    elif bad == "wide_index":
        D["alt"] = np.array([2**64-1], dtype=np.uint64)
    elif bad == "nan":
        S[0, 3, -1] = np.nan
    elif bad == "inf":
        S[0, 0, -1] = -np.inf
    elif bad == "precision":
        S = S.astype(np.float64)
    elif bad == "short_scores":
        S = S[:, :3]
    elif bad == "actual_length":
        A = A[:, 1:]
    elif bad == "bad_site":
        A[0, 0] = -1
    elif bad == "duplicate":
        A[0, 1] = A[0, 0]
    elif bad == "masked":
        S = np.ma.array(S)
    elif bad == "empty":
        S, A = S[:0], A[:0]
        D = {k: v[:0] for k, v in D.items()}
    with pytest.raises(ValueError):
        verify(D, S, A, T)
