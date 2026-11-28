"""Pretraining script end to end on tiny synthetic token chunks (CPU), then fine-tuning from it."""
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from tbshift.features.shape_context import ShapeContextParams
from tbshift.models.shape_transformer import ShapeTransformerHead

ROOT = Path(__file__).resolve().parents[1]


def _chunks(root: Path, n_bins: int, T: int = 16, per_chunk: int = 12):
    rng = np.random.default_rng(0)
    for c in range(2):
        d = root / f"chunk_{c:05d}"
        d.mkdir(parents=True)
        h = rng.random((per_chunk, T, n_bins)); h /= h.sum(-1, keepdims=True)
        pos = rng.random((per_chunk, T, 2))
        ang = rng.uniform(0, 2 * np.pi, (per_chunk, T, 1))
        tok = np.concatenate([h, pos, np.cos(ang), np.sin(ang)], -1).astype(np.float16)
        np.save(d / "tokens.npy", tok)
        np.save(d / "image_id.npy", np.array([f"img{c}_{i}" for i in range(per_chunk)]))
        (d / "meta.json").write_text(json.dumps({"n": per_chunk}))
    (root / "exclude.json").write_text(json.dumps(["img0_0"]))


def test_pretrain_then_finetune(tmp_path):
    n_bins = ShapeContextParams().n_bins
    tokens = tmp_path / "tokens"
    _chunks(tokens, n_bins)
    env = {**os.environ, "TBSHIFT_RUNS": str(tmp_path / "runs")}
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "pretrain_shape_mpm.py"), "--tokens", str(tokens),
                        "--device", "cpu", "--epochs", "2", "--warmup", "1", "--batch", "4", "--workers", "0",
                        "--d-model", "32", "--depth", "1", "--heads", "4", "--ff", "64", "--holdout", "0.1"],
                       capture_output=True, text=True, env=env, cwd=ROOT)
    assert r.returncode == 0, r.stdout + r.stderr
    enc = next((tmp_path / "runs").glob("*_pretrain_shape_mpm/encoder.pt"))
    log = [json.loads(x) for x in (enc.parent / "log.jsonl").read_text().splitlines()]
    assert len(log) == 2 and all(np.isfinite(e["holdout_loss"]) for e in log)

    rng = np.random.default_rng(1)
    X = rng.random((40, 16, n_bins + 4)).astype(np.float32)
    y = np.repeat([0, 1], 20)
    head = ShapeTransformerHead(d_model=32, depth=1, heads=4, ff=64, max_epochs=2, patience=2,
                                device="cpu", pretrained=str(enc))
    head.fit(X, y)
    assert head.decision_function(X).shape == (40,)
    np.testing.assert_allclose(head.mean_, np.asarray(__import__("torch").load(enc, weights_only=False)["mu"]))
