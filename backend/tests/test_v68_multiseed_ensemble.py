"""V6.8 Unit & Integration Tests — Multi-Seed Logit Aggregation & Calibrated Neural Blending."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ml.experiments.v6_programme.run_v68_multiseed_ensemble import (
    HAS_TORCH,
    aggregate_multiseed_logits,
    fit_predict_calibrated_neural_blend,
    _pad_encoded_batch,
)


def test_aggregate_multiseed_logits_reduces_variance_and_counts_models() -> None:
    rng = np.random.default_rng(2026)
    signal_oof = rng.normal(0.0, 1.5, size=(60, 4)).astype(np.float32)
    signal_te = rng.normal(0.0, 1.5, size=(20, 4)).astype(np.float32)

    s_oofs = [signal_oof + rng.normal(0.0, 0.8, size=(60, 4)).astype(np.float32) for _ in range(5)]
    s_tes = [
        signal_te[None, :, :] + rng.normal(0.0, 0.8, size=(7, 20, 4)).astype(np.float32)
        for _ in range(5)
    ]

    m_oof, m_te, n_models = aggregate_multiseed_logits(s_oofs, s_tes)
    assert n_models == 35
    assert m_oof.shape == (60, 4)
    assert m_te.shape == (20, 4)
    # 5-seed average MSE vs true underlying signal is strictly lower than single-seed MSE
    mse_1s = float(np.mean((s_oofs[0] - signal_oof) ** 2))
    mse_5s = float(np.mean((m_oof - signal_oof) ** 2))
    assert mse_5s < 0.45 * mse_1s


def test_calibrated_neural_blend_crossfit_isolation_and_simplex() -> None:
    rng = np.random.default_rng(42)
    n_tv, n_te = 84, 24
    labels = ["negative", "neutral", "positive"]
    y_true = np.array([i % 3 for i in range(n_tv)], dtype=np.int64)
    folds = []
    for k in range(7):
        va = list(range(k * 12, (k + 1) * 12))
        tr = [i for i in range(n_tv) if i not in set(va)]
        folds.append((tr, va))

    eye = np.eye(3, dtype=np.float64)[y_true]
    p1 = np.clip(0.75 * eye + 0.12 * rng.uniform(0, 1, size=(n_tv, 3)), 1e-4, 1.0)
    p1 /= p1.sum(axis=1, keepdims=True)
    p2 = np.clip(0.70 * eye + 0.15 * rng.uniform(0, 1, size=(n_tv, 3)), 1e-4, 1.0)
    p2 /= p2.sum(axis=1, keepdims=True)

    te1 = np.full((n_te, 3), 1.0 / 3.0)
    out = fit_predict_calibrated_neural_blend(
        task="sentiment",
        folds=folds,
        y_true=y_true,
        oof_prob_candidates=[p1, p2],
        test_prob_candidates=[te1, te1],
        labels=labels,
        candidate_names=["primary_35m", "comp_21m"],
        step_units=10,
    )
    assert abs(sum(out["mean_weights"].values()) - 1.0) < 1e-3
    assert all(w >= 0.0 for w in out["mean_weights"].values())
    assert out["oof_probs"].shape == (n_tv, 3)
    assert out["test_probs"].shape == (n_te, 3)
    assert out["oof_eval"]["macro_f1"] > 0.90


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch optional in base runtime")
def test_pad_encoded_batch_preserves_right_padding_and_masks() -> None:
    batch = [
        {"input_ids": [0, 11, 12, 2], "token_type_ids": [0, 0, 1, 1]},
        {"input_ids": [0, 21, 2], "token_type_ids": [0, 0, 0]},
    ]
    out = _pad_encoded_batch(batch, pad_token_id=1, use_tti=True)
    assert out["input_ids"].tolist() == [[0, 11, 12, 2], [0, 21, 2, 1]]
    assert out["attention_mask"].tolist() == [[1, 1, 1, 1], [1, 1, 1, 0]]
    assert out["token_type_ids"].tolist() == [[0, 0, 1, 1], [0, 0, 0, 0]]


def test_v68_artifact_zero_leakage_when_present() -> None:
    art = ROOT / "ml" / "artifacts" / "v6_8_multiseed_ensemble" / "v68_multiseed_summary.json"
    if art.is_file():
        doc = json.loads(art.read_text(encoding="utf-8"))
        assert doc["zero_test_leakage"] is True
        assert set(doc["locked_champions_by_task"].keys()) == {
            "issue",
            "sentiment",
            "emotion",
            "response",
            "solution",
        }
