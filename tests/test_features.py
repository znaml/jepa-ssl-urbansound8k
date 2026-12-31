import numpy as np
import pytest
import torch

from jepa_ssl.data.features import FeatureSpec, extract_features


@pytest.fixture
def spec():
    return FeatureSpec()


def test_feature_shape(spec):
    audio = np.random.randn(spec.max_samples).astype(np.float32) * 0.1
    feat = extract_features(audio, spec)
    assert feat.shape[0] == 4
    assert feat.shape[1] == spec.n_mels
    assert feat.dtype == torch.float32


def test_each_channel_is_normalised(spec):
    audio = np.random.randn(spec.max_samples).astype(np.float32) * 0.1
    feat = extract_features(audio, spec)
    assert torch.allclose(feat.mean(dim=(1, 2)), torch.zeros(4), atol=1e-3)


def test_short_clip_is_padded_to_fixed_length(spec):
    short = np.random.randn(spec.max_samples // 2).astype(np.float32) * 0.1
    long = np.random.randn(spec.max_samples * 2).astype(np.float32) * 0.1
    assert extract_features(short, spec).shape == extract_features(long, spec).shape


def test_fingerprint_changes_with_parameters():
    assert FeatureSpec().fingerprint() != FeatureSpec(n_mels=64).fingerprint()


def test_contrast_resize_variants_differ_but_share_shape():
    audio = np.random.RandomState(0).randn(FeatureSpec().max_samples).astype(np.float32) * 0.1
    z = extract_features(audio, FeatureSpec(contrast_resize="zoom"))
    i = extract_features(audio, FeatureSpec(contrast_resize="interpolate"))
    assert z.shape == i.shape
    assert torch.equal(z[:3], i[:3])            # log-mel / delta / delta-delta are unaffected
    assert not torch.allclose(z[3], i[3])       # only the contrast channel changes


def test_resize_variants_get_separate_cache_namespaces():
    assert FeatureSpec(contrast_resize="zoom").fingerprint() != FeatureSpec(contrast_resize="interpolate").fingerprint()
