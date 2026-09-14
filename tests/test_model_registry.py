import pytest

from starccato_lvk.analysis import model_registry


@pytest.mark.parametrize(
    "model_id",
    ["blip", "blip_o3_pca8", "blip_o2_gengli"],
)
def test_registered_blip_models_are_resolved_by_name(model_id, monkeypatch):
    sentinel = object()
    monkeypatch.setattr(model_registry, "get_model", lambda spec: sentinel)
    assert model_registry.resolve_model(model_id) is sentinel
    assert model_registry.model_label(model_id) == model_id
    assert model_registry.is_blip_like(model_id)


def test_unknown_model_is_rejected(tmp_path):
    with pytest.raises(ValueError, match="Unknown model"):
        model_registry.resolve_model(str(tmp_path / "missing"))
