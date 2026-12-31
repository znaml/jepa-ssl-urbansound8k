import torch

from jepa_ssl.models.backbone import BACKBONE_DIM, Backbone
from jepa_ssl.models.jepa import JEPA, collapse_stats, cosine_loss


def _dummy_batch():
    return torch.randn(2, 4, 128, 345)  # (B, channels, mels, frames) for a 4 s clip


def test_backbone_output_channels():
    out = Backbone().eval()(_dummy_batch())
    assert out.shape[0] == 2
    assert out.shape[1] == BACKBONE_DIM


def test_jepa_forward_shapes_and_finite_loss():
    model = JEPA(Backbone(), dim=BACKBONE_DIM, mask_ratio=0.65)
    pred, target = model(_dummy_batch())
    assert pred.shape == target.shape == (2, BACKBONE_DIM)
    assert torch.isfinite(cosine_loss(pred, target))


def test_cosine_loss_is_zero_for_identical_inputs():
    z = torch.randn(3, 8)
    assert cosine_loss(z, z).abs().item() < 1e-5


def test_collapse_stats_returns_finite_values():
    var, norm = collapse_stats(torch.randn(16, 240))
    assert var > 0 and norm > 0


def test_parameter_counts_match_thesis():
    from jepa_ssl.models.supervised import SupervisedClassifier

    count = lambda m: sum(p.numel() for p in m.parameters())
    assert count(Backbone()) == 989_654                       # thesis "989,654" (encoder only)
    assert count(SupervisedClassifier()) == 992_544           # encoder + LayerNorm/Linear head
    model = JEPA(Backbone(), dim=BACKBONE_DIM, mask_ratio=0.65)
    assert count(model.online_encoder) == 1_453_574           # thesis Section 3.5
    assert count(model) == 3_605_068                          # thesis Section 3.5 (full JEPA)


def test_supervised_checkpoint_keys_feed_the_ssl_backbone(tmp_path):
    from jepa_ssl.models.backbone import load_pretrained_backbone
    from jepa_ssl.models.supervised import SupervisedClassifier

    sup = SupervisedClassifier()
    path = tmp_path / "sup.pth"
    torch.save({"epoch": 1, "model_state_dict": sup.state_dict(), "val_f1": 0.5}, path)
    backbone, _ = load_pretrained_backbone(path)
    for (k, a), (_, b) in zip(sup.state_dict().items(), backbone.state_dict().items()):
        if "head" not in k and "pool" not in k:
            assert torch.equal(a, b), k
