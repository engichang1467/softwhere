import pytest

pytest.importorskip("torch")

from tools.profile_refcoco import check_protocol, options


def test_pinned_inputs_and_fresh_folder(tmp_path):
    a = ["--pilot", str(tmp_path / "run"), "--data-dir", str(tmp_path / "data"),
         "--lookwhere-checkpoint", "teacher", "--seed", "42", "--arm", "C",
         "--update", "128", "--checkpoint-sha256", "d" * 64, "--output"]
    assert options(a + [str(tmp_path / "trace")]).update == 128
    assert options(["X" if arg == "C" else arg for arg in a] + [str(tmp_path / "trace")]).arm == "X"
    for suffix in ("data/c", "run/a", "."):
        with pytest.raises(SystemExit):
            options(a + [str(tmp_path / suffix)])
    a[-2] = "invalid"
    with pytest.raises(SystemExit):
        options(a + [str(tmp_path / "trace")])


def test_profile_requires_original_audit_and_batch():
    p = dict(dataset="refcoco", manifest="x", device_type="tpu", world_size=4, engineering=False,
             batch_size=64, grad_acc_steps=4, effective_batch=256, distill_steps=600, max_steps=2000)
    assert check_protocol(p, False, "x") == 16
    for k, v in dict(dataset="other", manifest="z", device_type="cuda", world_size=1, engineering=True,
                     batch_size=60, grad_acc_steps=3, effective_batch=64, distill_steps=2, max_steps=128).items():
        with pytest.raises(ValueError):
            check_protocol(dict(p, **{k: v}), False, "x")

