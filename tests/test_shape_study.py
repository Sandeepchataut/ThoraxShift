"""shape_study.py end to end on synthetic tokens: all parts, resume, analysis structure."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import torch

from tbshift.models.shape_transformer import ShapeEncoder, ShapeTransformerHead

ROOT = Path(__file__).resolve().parents[1]
SMALL = {"d_model": 16, "depth": 1, "heads": 2, "ff": 32}


def _load():
    spec = importlib.util.spec_from_file_location("shape_study", ROOT / "scripts" / "shape_study.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _data(n=40, T=8, D=12, shift=0.0, seed=0):
    rng = np.random.default_rng(seed)
    y = np.repeat([0, 1], n // 2)
    tok = rng.normal(shift, 1, (n, T, D)).astype(np.float32)
    tok[y == 1, :, 0] += 1.5
    return {"image_id": np.array([f"i{seed}_{k}" for k in range(n)]), "label": y, "tokens": tok,
            "sc_pooled": tok.mean(1), "skipped": np.array([], dtype="U"), "skip_reason": np.array([], dtype="U")}


def test_study_runs_and_resumes(tmp_path, monkeypatch):
    mod = _load()
    data = {"a": _data(seed=0), "b": _data(shift=0.3, seed=1), "c": _data(shift=-0.3, seed=2)}
    monkeypatch.setattr(mod, "cached_tokens", lambda d, *a, **k: data[d])
    monkeypatch.setattr(mod, "new_run", lambda name, cfg: (tmp_path / "run").mkdir() or tmp_path / "run")

    enc = ShapeEncoder(12, SMALL["d_model"], SMALL["depth"], SMALL["heads"], SMALL["ff"])
    ck = tmp_path / "encoder.pt"
    torch.save({"encoder": enc.state_dict(), "mu": np.zeros(12, np.float32), "sd": np.ones(12, np.float32),
                "arch": SMALL}, ck)

    orig = mod.estimator

    def small(name, seed, device, pretrained):
        kind, est, grid = orig(name, seed, device, pretrained)
        if kind == "tokens":
            est = ShapeTransformerHead(seed=seed, device="cpu", max_epochs=2, patience=2,
                                       pretrained=est.pretrained, **SMALL)
        return kind, est, grid
    monkeypatch.setattr(mod, "estimator", small)

    argv = ["shape_study.py", "--pretrained", str(ck), "--datasets", "a", "b", "c",
            "--seeds", "0", "1", "--device", "cpu", "--jobs", "1"]
    monkeypatch.setattr(sys, "argv", argv)
    mod.main()
    run = tmp_path / "run"
    assert len(list((run / "parts").glob("*.npz"))) == 3 * 9 * 2
    m = json.loads((run / "metrics.json").read_text())
    assert len(m["contrasts"]["cross|sc_transformer_pretrained-vs-sc_transformer"]) == 6
    assert len(m["contrasts"]["in_domain|all_contrasts"]) == 9
    assert "at_source_threshold" in m["per_model"]["sc_svm|a->b"]

    # resume: delete one part, rerun, it is recomputed and nothing else changes
    victim = run / "parts" / "sc_svm__a_to_b__seed1.npz"
    victim.unlink()
    monkeypatch.setattr(sys, "argv", argv + ["--resume", str(run)])
    mod.main()
    assert victim.exists()
