# Frozen donor replay smoke check

[Registration before scoring](https://github.com/engichang1467/softwhere/pull/84#issuecomment-8111905412) · [Tested code and commands](https://github.com/engichang1467/softwhere/blob/23ac2fe92668f21489fb3c3ca9dbc2d50d37d2fd/docs/textaware-74-frozen-donor-sites.md) · [Aggregate receipt](smoke.json)

Four TPU v6e chips completed one historical pair each for B42, D42, D43 and B43. Each pair contributed two directions and thirteen conditions. Across the same four photographs, the independent verifier accepted all 16 rank receipts and 416 condition outcomes. The identity sham, image-only invariance and prior D anchors passed. The CPU verifier reconstructed the completion record and used zero bootstrap draws.

This is an engineering check of frozen paths. The four photographs were previously examined. They cannot support an estimate of accuracy improvement. The complete 1,538-photo donor replay and the fresh reader gates remain outstanding.

The remote process exited 0 after 310 seconds. A client disconnect did not interrupt it. The time includes startup and sealing, without enough warm measurements to extrapolate the full panel accurately. This test did not capture a new XProf trace. No checkpoint, per-example output or private data is included here.

SHA-256 of the public receipt is `25979d440b6881070a75bc092c5ce79f5e7a3432d6b194f442037d90a5d554ae`.
