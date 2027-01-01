# Issue #76 | Four-patch replacement and shared layout

[Tracker](https://github.com/engichang1467/softwhere/issues/73#issuecomment-8260232779) · [Issue #76](https://github.com/engichang1467/softwhere/issues/76) · [Issue #79 attribution rule](https://github.com/engichang1467/softwhere/issues/79#issuecomment-8111387963)

Run only as an extractor check on generated tensors. No reader checkpoint or scientific panel is accepted. Use the locked CPU environment and the verified teacher.

```bash
export PYTHONPATH="$PWD:$PWD/lookwhere" SOFTWHERE_BACKEND=cpu
export OMP_NUM_THREADS=6 MKL_NUM_THREADS=6
python -m tools.probe_replay_raster --synthetic --teacher "$TEACHER"
python -m pytest -q tests/test_replay_raster.py tests/test_refcoco_menu.py
```

Reuse the same ordered 68+4 layout, recipient prefix, and normalized 154-pixel preview. For the original H, fully enlarged R and four-location R4 inputs, check actual pre-attention positions against dense patch projection. Independently draw four 14×14 rectangles from raster IDs. Require equality with R inside those rectangles and H everywhere else. The selected area is 784 pixels. Identical pixel values can legitimately yield fewer observed changes. Distinguish transformed pixel indices from the last four slots in a sorted sequence.

Repeat bilinear and bicubic on all four menu options, using both generated inputs in each of the three artificial pairs. Compare unchanged H media across interpolation settings. This catches leakage and selection-order errors before any scoring. An incorrect donor or a different question cannot enter this renderer.

For future headroom inference retain all ties and invalid decodes. Compare the independent best H choices against default, seeded random and the best common option on the same photo. Preserve all H winners for R4. Require the real four Issue #80 passes and the ten Issue #76 passes in the same frozen pair before a separate pilot decision. No switch in this diagnostic can authorize training.
