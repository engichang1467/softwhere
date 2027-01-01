# Issue #77 | A common shift can change both selected groups

This extends the [synthetic objective checks in PR #120](https://github.com/engichang1467/softwhere/pull/120) while training stays paused. It computes closed-form scores on invented labels. It never fits or evaluates a learned policy.

## Algebra

For a given pair of options let h1, h2 be the original margin differences and r1, r2 their preview counterparts. Write g = (r1 − r2)/2. The pointwise half-replay targets are h1 − r1/2 and h2 − r2/2. Adding the shared term (r1 + r2)/4 to both gives h1 − g/2 and h2 + g/2.

At the latter scores the two base residuals are −g/2 and +g/2. The paired auxiliary residual is +g/2. Its derivatives with respect to the two predicted differences have opposite signs and magnitude 1/2. Consequently the derivatives cancel exactly for any differentiable even loss with equal base and auxiliary group weights. For unit Huber at λ=1 this also holds outside the quadratic part. Convexity gives a global minimum in unconstrained score space. This argument does not imply uniqueness or that a shared neural scorer can attain it.

The shared term is constant across requests for a particular option, but can differ between options. Thus the contrast is preserved while argmax can change. Neither formula is deployable because it uses both requests and reference-derived targets.

## Reproduce

```bash
export PYTHONPATH="$PWD:$PWD/lookwhere" OMP_NUM_THREADS=1
python -m tools.probe_paired_credit --synthetic
python -m pytest -q tests/test_paired_credit.py tests/test_menu_objectives.py
```

Score the complete set of 256 scripted joint winning masks per artificial reader table at scales 1/16, 1 and 8. Use canonical first-index ties and report changes with unique winners separately. Count repairs and harms before averaging. Verify gradients of score variables only. These are software cases, not a distribution of natural images. Real selector fitting requires prior reader and menu passes and a separate decision.
