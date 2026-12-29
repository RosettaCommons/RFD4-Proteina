"""Backend selection without installing a GPU runtime."""

from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from rfproteina.nn import bioir_full
from rfproteina.nn.execution import configure_backend


@pytest.fixture
def model(monkeypatch):
    monkeypatch.setattr(torch.version, "cuda", "13.2")
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(bioir_full, "require_bioir", Mock())
    return SimpleNamespace(inf_cfg=SimpleNamespace(args={}), _full_bioir_options=None)


def test_auto_prefers_compatible_runtime_and_resets_reused_model(model):
    configure_backend(model, {"inference_backend": "auto", "bioir": {"max_graphs": 2}})
    assert model._full_bioir_options == {"max_graphs": 2}
    configure_backend(model, {"inference_backend": "native"})
    assert model._full_bioir_options is None
    bioir_full.require_bioir.assert_called_once_with(model)


@pytest.mark.parametrize("error", [ImportError, bioir_full.BioIRCompatibilityError])
def test_only_auto_falls_back_when_bioir_is_unavailable(model, error):
    bioir_full.require_bioir.side_effect = error("incompatible runtime")
    configure_backend(model, {})
    assert model._full_bioir_options is None
    with pytest.raises(error, match="incompatible runtime"):
        configure_backend(model, {"inference_backend": "bioir"})


def test_auto_respects_native_options_and_cpu(model, monkeypatch):
    configure_backend(model, {"nn": {"attention_type": "torch"}})
    with pytest.raises(ValueError, match="nn.* overrides"):
        configure_backend(model, {"inference_backend": "bioir", "nn": {"attention_type": "torch"}})
    configure_backend(model, {"hardware": {"accelerator": "cpu"}})
    model.search_strategy = object()
    configure_backend(model, {})
    model.search_strategy = None
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    configure_backend(model, {})
    bioir_full.require_bioir.assert_not_called()


def test_auto_does_not_hide_unexpected_errors(model):
    with pytest.raises(ValueError, match="max_graphs"):
        configure_backend(model, {"bioir": {"max_graphs": 1}})
    bioir_full.require_bioir.side_effect = RuntimeError("unexpected failure")
    with pytest.raises(RuntimeError, match="unexpected failure"):
        configure_backend(model, {})
