"""Shape-Context Transformer and masked point modelling.

ShapeContextTransformer
    A set transformer over thoracic edge-point tokens (tbshift.features.shape_tokens). No positional
    encoding is added: each token already carries its normalised (row, col), and the encoder is
    permutation-invariant over points. A learned [CLS] token gives the image-level TB logit.

MaskedPointModel  (self-supervised pretraining, no labels)
    Hide a random fraction of the points. The encoder sees only the visible tokens; a small
    decoder receives the encoded visible tokens plus one query per hidden point, built from that
    point's position alone, and predicts the hidden point's shape-context histogram and edge
    orientation. Loss: cross-entropy between predicted and true histograms (both distributions
    over the log-polar bins) + squared error on the orientation. The pretrained encoder then
    initialises ShapeContextTransformer.

ShapeTransformerHead
    sklearn-style estimator (fit / decision_function) so the transformer runs through exactly the
    same evaluation protocols and statistics as every other model (tbshift.eval.protocol).
"""
from __future__ import annotations

import numpy as np
import torch
from torch import nn

from tbshift.models.heads import TorchHead


class ShapeEncoder(nn.Module):
    def __init__(self, d_in: int, d_model: int = 128, depth: int = 4, heads: int = 4,
                 ff: int = 256, dropout: float = 0.1):
        super().__init__()
        self.embed = nn.Linear(d_in, d_model)
        self.cls = nn.Parameter(torch.zeros(1, 1, d_model))
        nn.init.normal_(self.cls, std=0.02)
        layer = nn.TransformerEncoderLayer(d_model, heads, ff, dropout, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.blocks = nn.TransformerEncoder(layer, depth, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d_model)

    def forward(self, x, key_padding_mask=None):
        """x: (B, T, d_in) -> (cls (B, d), tokens (B, T, d)). key_padding_mask True = ignore."""
        h = self.embed(x)
        h = torch.cat([self.cls.expand(len(h), -1, -1), h], dim=1)
        if key_padding_mask is not None:
            pad = torch.zeros(len(h), 1, dtype=torch.bool, device=h.device)
            key_padding_mask = torch.cat([pad, key_padding_mask], dim=1)
        h = self.norm(self.blocks(h, src_key_padding_mask=key_padding_mask))
        return h[:, 0], h[:, 1:]


class ShapeContextTransformer(nn.Module):
    def __init__(self, d_in: int, d_model: int = 128, depth: int = 4, heads: int = 4,
                 ff: int = 256, dropout: float = 0.1):
        super().__init__()
        self.encoder = ShapeEncoder(d_in, d_model, depth, heads, ff, dropout)
        self.head = nn.Linear(d_model, 1)

    def forward(self, x, token_drop: float = 0.0):
        mask = None
        if self.training and token_drop > 0:
            mask = torch.rand(x.shape[:2], device=x.device) < token_drop     # True = dropped
            mask[:, 0] = False                                               # never drop all
        cls, _ = self.encoder(x, mask)
        return self.head(cls).squeeze(-1)


class MaskedPointModel(nn.Module):
    def __init__(self, encoder: ShapeEncoder, n_bins: int, d_dec: int = 128, dec_depth: int = 2,
                 heads: int = 4, mask_ratio: float = 0.4):
        super().__init__()
        self.encoder, self.n_bins, self.mask_ratio = encoder, n_bins, mask_ratio
        d_model = encoder.embed.out_features
        self.enc_to_dec = nn.Linear(d_model, d_dec)
        self.query = nn.Sequential(nn.Linear(2, d_dec), nn.GELU(), nn.Linear(d_dec, d_dec))
        layer = nn.TransformerEncoderLayer(d_dec, heads, 2 * d_dec, 0.0, activation="gelu",
                                           batch_first=True, norm_first=True)
        self.decoder = nn.TransformerEncoder(layer, dec_depth, enable_nested_tensor=False)
        self.out_hist = nn.Linear(d_dec, n_bins)
        self.out_orient = nn.Linear(d_dec, 2)

    def loss(self, x_std, hist, pos, orient, generator=None):
        """x_std: standardised tokens (B, T, D); hist (B, T, n_bins) true L1-normalised
        histograms; pos (B, T, 2) normalised positions; orient (B, T, 2)."""
        B, T, _ = x_std.shape
        n_mask = int(round(self.mask_ratio * T))
        order = torch.rand(B, T, generator=generator, device=x_std.device).argsort(1)
        hid, vis = order[:, :n_mask], order[:, n_mask:]
        take = lambda a, idx: torch.gather(a, 1, idx[..., None].expand(-1, -1, a.shape[-1]))
        _, enc = self.encoder(take(x_std, vis))
        q = self.query(take(pos, hid))
        h = self.decoder(torch.cat([self.enc_to_dec(enc), q], dim=1))[:, -n_mask:]
        logp = torch.log_softmax(self.out_hist(h), -1)
        ce = -(take(hist, hid) * logp).sum(-1)
        mse = ((self.out_orient(h) - take(orient, hid)) ** 2).sum(-1)
        return (ce + mse).mean()


class ShapeTransformerHead(TorchHead):
    """TorchHead training loop (class-weighted BCE, AdamW, early stopping on the AUC of a
    stratified validation split of the training data, standardisation from the training portion
    only) with the Shape-Context Transformer as the network."""

    def __init__(self, d_model=128, depth=4, heads=4, ff=256, dropout=0.1, token_drop=0.2,
                 lr=3e-4, weight_decay=0.05, batch_size=32, max_epochs=100, patience=15,
                 val_fraction=0.15, seed=0, device="auto", pretrained=None):
        super().__init__(arch="sc_transformer", hidden=d_model, attn_dim=0, dropout=dropout,
                         token_drop=token_drop, lr=lr, weight_decay=weight_decay,
                         batch_size=batch_size, max_epochs=max_epochs, patience=patience,
                         val_fraction=val_fraction, seed=seed, device=device)
        self.d_model, self.depth, self.heads, self.ff = d_model, depth, heads, ff
        self.pretrained = pretrained          # path to encoder.pt from pretrain_shape_mpm.py

    def _checkpoint(self):
        ck = torch.load(self.pretrained, map_location="cpu", weights_only=False)
        want = {"d_model": self.d_model, "depth": self.depth, "heads": self.heads, "ff": self.ff}
        got = {k: ck["arch"][k] for k in want}
        if got != want:
            raise ValueError(f"pretrained encoder architecture {got} != head {want}")
        return ck

    def _fit_stats(self, X, rows):
        # A pretrained encoder expects the standardisation it was pretrained with (computed on
        # the unlabelled pretraining set, never on evaluation data).
        if self.pretrained is None:
            return super()._fit_stats(X, rows)
        ck = self._checkpoint()
        return np.asarray(ck["mu"], np.float32), np.asarray(ck["sd"], np.float32)

    def _make_net(self, d_in: int):
        net = ShapeContextTransformer(d_in, self.d_model, self.depth, self.heads, self.ff, self.dropout)
        if self.pretrained is not None:
            net.encoder.load_state_dict(self._checkpoint()["encoder"])
        return net


def histogram_targets(tokens: np.ndarray, n_bins: int):
    """Split raw (unstandardised) tokens into MPM targets: histograms, positions, orientation."""
    return tokens[..., :n_bins], tokens[..., n_bins:n_bins + 2], tokens[..., n_bins + 2:n_bins + 4]
