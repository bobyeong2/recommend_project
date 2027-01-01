import pytest
import torch

from app.api.v1.endpoints.recommendations import get_recommender
from app.ml.inference.predictor import MovieRecommender
from app.ml.models.ncf import NCF


def test_get_recommender_follows_reload(monkeypatch):
    monkeypatch.setenv("SKIP_MODEL_LOAD", "true")
    monkeypatch.setattr(MovieRecommender, "_instance", None)

    original = get_recommender()
    assert get_recommender() is original

    MovieRecommender.reload()
    replacement = MovieRecommender()
    assert replacement is not original
    assert get_recommender() is replacement
    assert get_recommender() is replacement


@pytest.mark.parametrize(
    "metadata, expected",
    [
        ({"rating_mean": 8.25, "rmse": 1.3}, 8.25),
        ({"rating_mean": 6.5}, 6.5),
        ({"rmse": 1.3}, 7.0),
        ({"rating_mean": None}, 7.0),
        ({"rating_mean": float("nan")}, 7.0),
        ({"rating_mean": float("inf")}, 7.0),
        ({"rating_mean": 10.1}, 7.0),
        ({"rating_mean": True}, 7.0),
    ],
)
def test_checkpoint_predictions(tmp_path, monkeypatch, caplog, metadata, expected):
    monkeypatch.delenv("SKIP_MODEL_LOAD", raising=False)
    monkeypatch.setattr(MovieRecommender, "_instance", None)
    config = {"embedding_dim": 4, "mlp_layers": [8, 4], "dropout": 0.0}
    model = NCF(n_users=2, n_items=2, **config)
    # Zero logits give a deterministic 5.5, distinct from every fallback.
    with torch.no_grad():
        model.predict_layer.weight.zero_()
        model.predict_layer.bias.zero_()
    path = tmp_path / "ncf.pth"
    torch.save({
        "n_users": 2,
        "n_items": 2,
        "user_mapping": {10: 0},
        "service_user_mapping": {42: 1},
        "item_mapping": {20: 0, 21: 1},
        "config": config,
        "model_state_dict": model.state_dict(),
        **metadata,
    }, path)

    predictor = MovieRecommender(str(path))
    assert predictor.global_mean == expected
    assert predictor.predict(42, [20]) == {20: 5.5}
    assert predictor.predict(42, [20, 99, 21]) == {20: 5.5, 99: expected, 21: 5.5}
    assert predictor.predict(999, [20, 99]) == {20: expected, 99: expected}
    assert caplog.text.count("Missing or invalid checkpoint rating_mean") == int(expected == 7.0)
