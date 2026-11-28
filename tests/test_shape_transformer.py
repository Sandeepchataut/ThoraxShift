"""Shape tokens, the Shape-Context Transformer and masked point modelling."""
import numpy as np
import torch
from sklearn.metrics import roc_auc_score

from tbshift.features import shape_context as sc
from tbshift.features import shape_tokens as st
from tbshift.models import shape_transformer as sx


def _ring_image(seed: int, size: int = 128) -> np.ndarray:
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:size, :size]
    img = np.zeros((size, size))
    for _ in range(6):
        cy, cx, r = rng.uniform(20, size - 20, 2).tolist() + [rng.uniform(6, 18)]
        img[(yy - cy) ** 2 + (xx - cx) ** 2 < r ** 2] = rng.uniform(0.4, 1.0)
    return img


def test_tokens_layout():
    p = sc.ShapeContextParams(n_points=50)
    out = st.tokens(_ring_image(0), None, "img_0", p)
    tok = out["tokens"]
    assert tok.shape == (50, st.token_dim(p))
    np.testing.assert_allclose(tok[:, :p.n_bins].sum(1), 1.0, atol=1e-5)        # histograms
    assert (tok[:, p.n_bins:p.n_bins + 2] >= 0).all() and (tok[:, p.n_bins:p.n_bins + 2] < 1).all()
    np.testing.assert_allclose(np.hypot(tok[:, -2], tok[:, -1]), 1.0, atol=1e-5)  # unit orientation


def test_tokens_refuse_short_point_sets():
    p = sc.ShapeContextParams(n_points=10_000)
    try:
        st.tokens(_ring_image(0), None, "img_0", p)
    except ValueError:
        return
    raise AssertionError("expected ValueError for too few edge points")


def test_transformer_is_permutation_invariant():
    torch.manual_seed(0)
    net = sx.ShapeContextTransformer(d_in=8, d_model=32, depth=2, heads=4, ff=64).eval()
    x = torch.randn(3, 20, 8)
    perm = torch.randperm(20)
    with torch.no_grad():
        torch.testing.assert_close(net(x), net(x[:, perm]), atol=1e-5, rtol=1e-5)


def test_masked_point_model_loss_decreases():
    torch.manual_seed(0)
    n_bins, T = 12, 30
    rng = np.random.default_rng(0)
    pos = rng.random((64, T, 2)).astype(np.float32)
    # Histogram depends smoothly on position, so it is predictable from visible neighbours.
    logits = np.stack([np.sin(3 * pos[..., 0] + k) + np.cos(2 * pos[..., 1] - k) for k in range(n_bins)], -1)
    hist = np.exp(logits) / np.exp(logits).sum(-1, keepdims=True)
    ang = 2 * np.pi * pos[..., :1]
    orient = np.concatenate([np.cos(ang), np.sin(ang)], -1)
    tok = torch.from_numpy(np.concatenate([hist, pos, orient], -1).astype(np.float32))
    enc = sx.ShapeEncoder(tok.shape[-1], d_model=32, depth=2, heads=4, ff=64, dropout=0.0)
    mpm = sx.MaskedPointModel(enc, n_bins, d_dec=32, dec_depth=1, heads=4)
    opt = torch.optim.AdamW(mpm.parameters(), lr=3e-3)
    h, p_, o = (torch.from_numpy(a.astype(np.float32)) for a in (hist, pos, orient))
    g = torch.Generator().manual_seed(0)
    first = None
    for step in range(150):
        loss = mpm.loss(tok, h, p_, o, generator=g)
        opt.zero_grad(); loss.backward(); opt.step()
        first = float(loss) if first is None else first
    assert float(loss) < 0.8 * first


def test_head_learns_a_shape_difference():
    rng = np.random.default_rng(0)
    n, T, d = 160, 24, 6
    y = np.repeat([0, 1], n // 2)
    X = rng.normal(size=(n, T, d)).astype(np.float32)
    X[y == 1, :, 0] += 1.0                           # class signal spread over all tokens
    head = sx.ShapeTransformerHead(d_model=32, depth=1, heads=4, ff=64, max_epochs=40, patience=10,
                                   batch_size=32, lr=1e-3, device="cpu")
    idx = rng.permutation(n)
    tr, te = idx[:120], idx[120:]
    head.fit(X[tr], y[tr])
    assert roc_auc_score(y[te], head.decision_function(X[te])) > 0.85
