"""Exercise LookWhere's real selector/extractor with tiny offline timm weights."""

import pytest
import torch
import torch.nn.functional as F

pytest.importorskip("transformers")

from test_ablation_features import weights  # noqa: F401
from test_textaware_model import IMAGE_TOKEN_ID, build_model
from textaware.model import TextAwareForConditionalGeneration
from textaware.train import build_model_config, parse_args
from patch_selection import select_per_map_nms_batched


def sparse_model(weights, **kwargs):
    checkpoint, head, _ = weights
    return build_model(open_gates=True, lookwhere_checkpoint=checkpoint,
                       selector_head=head, softwhere_topk_patches=None, **kwargs)


def test_sparse_defaults_and_transform(weights, monkeypatch):
    from PIL import Image
    from textaware.data import FlamingoProcessor
    from softwhere_experiment_utils import image_transform

    args = parse_args(["--data-dir", "unused", "--lookwhere-checkpoint", str(weights[0])])
    config = build_model_config(args)
    assert (config.num_media_tokens, config.num_foveal_tokens, config.softwhere_nms_min_dist) == (72, 4, 2)
    assert (config.image_size, config.vision_grid_size, config.vision_hidden_size) == (518, 37, 768)
    assert args.diversity_loss_weight == 0
    monkeypatch.setattr("textaware.data.AutoTokenizer.from_pretrained", lambda *a, **kw: lambda *a, **kw: {})
    processor = FlamingoProcessor(config)
    image = Image.new("RGB", (80, 60), color="red")
    expected = image_transform()(image)[None]
    torch.testing.assert_close(processor("", images=image)["pixel_values"], expected)
    torch.testing.assert_close(processor("", images=[image, image])["pixel_values"], expected.expand(2, -1, -1, -1))


@pytest.mark.parametrize("budget", [16, 72, 128, 136])
def test_sparse_sites_positions_and_teacher_kl(weights, budget):
    model = build_model(lookwhere_checkpoint=weights[0], selector_head=weights[1],
                        softwhere_topk_patches=budget)
    vision = model.vision_encoder
    saved_head = torch.load(weights[1], map_location="cpu", weights_only=True)
    for name, tensor in model.resampler.head.state_dict().items():
        assert torch.equal(tensor, saved_head[name])
    inputs = []
    vision.extractor.model.blocks.register_forward_pre_hook(lambda _, args: inputs.append(args[0]))
    pixels = torch.randn(1, 3, 518, 518)
    with torch.no_grad():
        teacher = vision.selector(pixels, fp32_resize=True)
        assert teacher["patch_tokens"].shape[1] == 121
        with torch.autocast("cpu", dtype=torch.bfloat16):
            out = model.get_image_features(pixels)
        assert out["attn"].shape == (1, 4, 1369)
        assert out["attn"].dtype == out["spatial_kl"].dtype == torch.float32
        scores = out["attn"].amax(1)
        expected_kl = F.kl_div(scores.log_softmax(-1), teacher["selector_map"].softmax(-1),
                               reduction="batchmean")
        torch.testing.assert_close(out["spatial_kl"], expected_kl)
        ids = select_per_map_nms_batched(out["attn"], budget, 37, 2)
        assert torch.equal(out["patch_indices"], ids)
        assert out["media_tokens"].shape == (1, budget, 64)
        assert len(inputs) == 1 and inputs[0].shape[1] == 5 + budget
        torch.testing.assert_close(inputs[0][:, :5], teacher["prefix_tokens"])
        vit = vision.extractor.model
        with torch.autocast("cpu", dtype=torch.bfloat16):
            expected = vit.patch_embed(pixels) + vit.pos_embed
        torch.testing.assert_close(inputs[0][:, 5:], expected[:, ids[0]], rtol=0, atol=0)


@pytest.mark.parametrize("mode", ["image_only", "question_aware"])
def test_sparse_answer_gradient_and_freezing(weights, mode):
    model = sparse_model(weights, selection_mode=mode, torch_dtype="bfloat16")
    model.configure_trainable_parameters()
    model.train()
    assert all(not module.training for module in model.vision_encoder.modules())
    ids = torch.tensor([[IMAGE_TOKEN_ID, 7, 8], [IMAGE_TOKEN_ID, 9, 8]])
    out = model(input_ids=ids, pixel_values=torch.randn(1, 3, 518, 518).expand(2, -1, -1, -1),
                labels=torch.tensor([[-100, -100, 8]] * 2),
                question_mask=torch.tensor([[0, 1, 0]] * 2))
    assert torch.equal(out.patch_indices[0], out.patch_indices[1]) == (mode == "image_only")
    assert out.spatial_kl.requires_grad
    out.loss.backward()
    assert all(not p.requires_grad and p.grad is None for p in model.vision_encoder.parameters())
    assert model.resampler.head.sr_refine[-1].weight.grad.norm() > 0
    if mode == "question_aware":
        assert model.resampler.question_projection.weight.grad.norm() > 0


def test_sparse_export(weights, tmp_path):
    model = sparse_model(weights)
    model.save_pretrained(tmp_path)
    weights[0].rename(tmp_path / "original.pt")
    weights[1].rename(tmp_path / "warm.pt")
    restored = TextAwareForConditionalGeneration.from_pretrained(tmp_path).eval()
    pixels = torch.randn(1, 3, 518, 518)
    with torch.no_grad():
        torch.testing.assert_close(model.get_image_features(pixels)["media_tokens"],
                                   restored.get_image_features(pixels)["media_tokens"])


def test_sparse_gates_learn_to_open_before_answer_only_probe(weights):
    model = build_model(lookwhere_checkpoint=weights[0], selection_mode="question_aware",
                        softwhere_topk_patches=72)
    optimizer = torch.optim.AdamW(model.configure_trainable_parameters(), lr=1e-4)
    model.train()
    batch = dict(input_ids=torch.tensor([[IMAGE_TOKEN_ID, 7, 8, 9]]),
                 question_mask=torch.tensor([[0, 1, 1, 0]]),
                 labels=torch.tensor([[-100, -100, -100, 9]]),
                 pixel_values=torch.randn(1, 3, 518, 518), use_cache=False)
    assert not any(model.gate_values().values())
    first = model(**batch)
    (first.loss + first.spatial_kl).backward()
    optimizer.step()
    optimizer.zero_grad(set_to_none=True)
    assert any(value > 0 for key, value in model.gate_values().items() if "attn" in key)
    model(**batch).loss.backward()
    grad = model.resampler.question_projection.weight.grad
    assert torch.isfinite(grad).all() and grad.norm() > 0
