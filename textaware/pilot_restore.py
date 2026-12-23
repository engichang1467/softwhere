"""Read the eight fixed PR #59 checkpoints for development only.

The final training checkpoint counts microbatches. The saved LR horizon is
unchanged. Use a fresh spec for each call to textaware.evaluate.restore,
which mutates the model config during construction. Never use the horizon
as evidence of completion or pass this panel to confirmation.
"""

from argparse import Namespace
from copy import deepcopy
from pathlib import Path

from textaware.evaluate import checkpoint_spec, restore
from textaware.pilot import digest
from tools import textaware_recovery_audit as recovery
from tools.profile_textaware import _file
from tools.textaware_pilot_report import ARMS as CAPTION_ARMS, _protocol


# SHA-256 of each canonical JSON object in the independent PR #59 rechecks.
# Each binds the actual checkpoint bytes, manifest, selector, training protocol,
# model tensors, AdamW moments and scheduler. No paths from the receipts are used.
_RECHECKS = {
    "S42": "134596b801216dae13d61f0ec49c6aea5333238b583004b7734716c86e94bb4d",
    "S43": "36a9c5b104b8828f512cafb880f2acd09857a722a57f48746bd175cd19e92709",
    "A42": "6024be54998ed133745392426edb23c42aaec2e4f2ec92f8138c05d04165cb47",
    "A43": "19188eb4de27b8cc46b8863fe2d6f9a63a90d6ca61ce86f9f0e409f8be073d1e",
    "B42": "5cb520ea5846a7cf70a3c06f8019347351091117674e60319a36111df5ed1bb8",
    "B43": "3e6efd8f0f5a72c1eba1ec61a46d34d13a882ed0d04c687dd720fd9c026dcafc",
    "C42": "c5bf0347f7eec46e5548da828b2d028f01135fddd6f3bd380bf738fe89976c25",
    "C43": "b413532a8af0b6552a9b6b23350e680f4d27d3bc4decb61c32806439fff46fd5",
    "D42": "99e5942667ffaa8dcf97a90239d2b1ca2b3646c8a1ec1e673d771341079bf6bf",
    "D43": "863eb2fd7cb909e1f498f13edb092f1c4350f5033c7ac6976e89cc14a000210d",
}


def _receipt(root, seed, stage):
    update = 600 if stage == "S" else 128
    name = f"{stage}{seed}-{update}.json"
    checked = recovery._json(_file(root / "rechecks" / name))
    if recovery._sha(checked) != _RECHECKS[f"{stage}{seed}"]:
        raise ValueError("Unrecognized PR #59 recheck")
    # Only the independent recheck also read the original manifest and its pin.
    receipt = recovery._json(_file(root / "receipts" / name))
    original = dict(checked, manifest_bytes_checked=False, manifest_digest_checked=False)
    if (recovery._bytes(original) != recovery._bytes(receipt)
            or any(checked[k] is not True for k in (
                "input_summary_checked", "manifest_bytes_checked", "manifest_digest_checked"))):
        raise ValueError("Inconsistent pilot receipts")

    return checked


def _verified(root, seed, stage, manifest):
    checked = _receipt(root, seed, stage)
    update = 600 if stage == "S" else 128
    # Recompute the final snapshot on CPU from its own bytes. The preceding
    # snapshot, captions and input report are outside this reader's scope.
    actual = recovery.audit(root, seed, stage, update, manifest_sha256=manifest)
    expected = dict(checked, manifest_bytes_checked=False, input_summary_checked=False)
    expected.pop("previous", None)
    if recovery._bytes(actual) != recovery._bytes(expected):
        raise ValueError("Checkpoint or source differs from PR #59")
    return actual


def pilot_spec(args, seed, arm, teacher_hash):
    """Return (config, checkpoint, identity, microbatches, protocol) for update 128."""
    if type(seed) is not int or seed not in (42, 43) or type(arm) is not str or arm not in CAPTION_ARMS:
        raise ValueError("Expected PR #59 seed and alignment arm")
    if getattr(args, "development", None) is not None or getattr(args, "confirmation", False):
        raise ValueError("Partial checkpoints are restricted to development")
    if not args.pilot or not args.lookwhere_checkpoint:
        raise ValueError("Missing pilot or teacher path")
    root = Path(args.pilot)
    folder = root / f"seed-{seed}"
    run = folder / f"seed-{seed}-{arm}"
    checkpoint = _file(run / "checkpoint_8192.pt")
    for path in (folder / "protocol.json", folder / "distill.pt", folder / "selector.pt", run / "config.json"):
        _file(path)
    protocol = _protocol(folder, seed)
    if teacher_hash != protocol["teacher"] or digest(Path(args.lookwhere_checkpoint)) != teacher_hash:
        raise ValueError("Wrong LookWhere teacher")
    settings = recovery._json(run / "config.json")["args"]
    # The original caption runs predate both dataset selection flags.
    if (("dataset" in settings) != ("engineering" in settings)
            or settings.get("dataset", "llava-pretrain") != "llava-pretrain"
            or settings.get("engineering", False) is not False):
        raise ValueError("Expected a caption pilot")
    if (type(settings.get("stop_after_updates")) is not int or settings["stop_after_updates"] != 128
            or settings.get("fixed_padding") is not True or settings.get("check_answer_every") != 32
            or settings.get("arms") != [arm] or settings.get("resume") != run.name):
        raise ValueError("Wrong PR #59 alignment stop or settings")
    # Reuse the native arm/selector/architecture checks and model config, but
    # never open the full-schedule path returned by checkpoint_spec.
    native = Namespace(pilot=root, lookwhere_checkpoint=args.lookwhere_checkpoint, cache_dir=args.cache_dir)
    config, _, identity, horizon_steps, recorded = checkpoint_spec(native, seed, arm, teacher_hash)
    if (recorded != protocol or horizon_steps != 2000 * 64
            or config.softwhere_variant != protocol["variant"] or config.softwhere_agg != protocol["aggregation"]):
        raise ValueError("Inconsistent pilot configuration")
    shared = _verified(root, seed, "S", protocol["manifest"])
    fit = _verified(root, seed, arm, protocol["manifest"])
    if (shared["checkpoint_sha256"] != fit["distill_sha256"]
            or shared["selector_sha256"] != fit["selector_sha256"]
            or fit["selector_sha256"] != identity["selector_sha256"]
            or fit["microbatches"] != 8192):
        raise ValueError("Wrong shared selector or alignment boundary")
    return config, checkpoint, identity, 8192, dict(protocol, completed_updates=128, development_only=True)


def restore_pilot(spec, device):
    """Restore a verified development spec without converting it to a random-init config.

    The native model populates config.text_config on first use. Giving that
    same object to its constructor again would skip pretrained Qwen weights.
    """
    config, path, identity, steps, protocol = spec
    if config.text_config is not None:
        raise ValueError("Consumed model config. Build a fresh pilot_spec")
    if (steps != 8192 or protocol.get("development_only") is not True
            or protocol.get("completed_updates") != 128 or protocol.get("max_steps") != 2000):
        raise ValueError("Expected a verified development checkpoint")
    seed, arm = identity["seed"], identity["arm"]
    evidence = _receipt(path.parents[2], seed, arm)
    if (digest(_file(path)) != evidence["checkpoint_sha256"]
            or digest(Path(config.lookwhere_checkpoint)) != evidence["teacher_sha256"]):
        raise ValueError("Checkpoint or teacher changed after verification")
    return restore((deepcopy(config), path, identity, steps, protocol), device)
