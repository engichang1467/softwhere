"""Check the actual README Bash commands without launching any workloads."""

import subprocess
from pathlib import Path

import pytest


README = (Path(__file__).resolve().parents[1] / "README.md").read_text()
RECIPE = README.split("#### Bounded two-backbone smoke test")[1].split("```bash")[1].split("```")[0]


def preview(tmp_path, recipe=RECIPE, **env):
    # Only shell builtins are available, even if someone changes the launch command.
    stubs = """
    record() { printf '%s\\0' "$@" ''; }
    make() { record make "$@"; }
    uv() { record uv "$@"; }
    """
    return subprocess.run(
        ["/bin/bash", "-c", stubs + recipe], cwd=tmp_path,
        env={"PATH": "", **env}, capture_output=True, text=True,
    )


def check_schedule(tmp_path, recipe):
    result = preview(tmp_path, recipe)
    assert result.returncode == 0, result.stderr
    data = str(tmp_path / "personal/refcoco-engineering-llama32")
    common = ["--data-dir", data, "--lookwhere-checkpoint", "lookwhere/lookwhere_dinov2.pt",
              "--device", "cpu", "--arms", *"ABCDX"]
    run = ["uv", "run", "--no-sync", "python", "-m"]
    expected = [["make", "prepare-refcoco", "REFCOCO_FLAGS=--download --engineering-only"]]
    for llm in ("qwen3", "llama32-3b-instruct"):
        out = str(tmp_path / "personal/textaware/llama32-smoke" / llm)
        train = [*run, "textaware.train", *common, "--llm", llm, "--engineering",
                 "--output-dir", out, "--seed", "42", "--distill-steps", "2",
                 "--max-steps", "2", "--batch-size", "1", "--grad-acc-steps", "1",
                 "--num-workers", "0", "--wandb-mode", "disabled", "--max-seq-len", "128"]
        expected.extend([
            [*run, "tools.verify_refcoco_tokens", "--data-dir", data, "--engineering", "--llm", llm],
            [*train, "--stop-after-updates", "1"],
            train,
            [*run, "textaware.evaluate_refcoco", *common, "--pilot", out, "--output", out + "-report",
             "--seeds", "42", "--update", "2", "--split", "engineering", "--limit", "1"],
        ])
    assert [cmd.split("\0") for cmd in result.stdout.split("\0\0") if cmd] == expected


def test_readme_smoke_schedule(tmp_path):
    check_schedule(tmp_path, RECIPE)


def test_smoke_training_defaults(tmp_path):
    pytest.importorskip("transformers")
    from textaware.train import build_model_config, parse_args

    for command in preview(tmp_path).stdout.split("\0\0"):
        argv = command.split("\0")
        if "textaware.train" in argv:
            args = parse_args(argv[argv.index("textaware.train") + 1:])
            cfg = build_model_config(args)
            assert args.engineering and args.dataset == "refcoco" and args.fixed_padding
            assert (cfg.resampler_type, cfg.softwhere_topk_patches, cfg.num_foveal_tokens) == ("softwhere", 72, 4)
            assert (args.max_steps, args.distill_steps, args.batch_size, args.grad_acc_steps) == (2, 2, 1, 1)


@pytest.mark.parametrize("removed", [
    "--engineering-only", "--engineering ", " D X", "--max-steps 2", "--distill-steps 2",
    "--stop-after-updates 1", "--limit 1",
])
def test_unsafe_schedule_rejected(tmp_path, removed):
    with pytest.raises(AssertionError):
        check_schedule(tmp_path, RECIPE.replace(removed, ""))


def test_refuse_distributed_or_reused_paths(tmp_path):
    for env in ({"WORLD_SIZE": "2"}, {"LOCAL_RANK": "0"}, {"RANK": "1"}):
        result = preview(tmp_path, **env)
        assert result.returncode and not result.stdout
    (tmp_path / "personal/refcoco-engineering-llama32").mkdir(parents=True)
    result = preview(tmp_path)
    assert result.returncode and result.stdout.strip() == "Choose fresh smoke paths"
