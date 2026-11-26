"""Self-supervised pretraining of the Shape-Context Transformer encoder by masked point modelling.

No labels are used. Input: token chunks from scripts/build_pretrain_tokens.py (after
scripts/check_pretrain_overlap.py has written exclude.json). Output: a run directory with
encoder.pt (encoder weights + the token standardisation used in pretraining + the architecture),
log.jsonl (train / held-out loss per epoch) and the usual provenance files.

Resumable: last.pt is written atomically after every epoch; --resume <run dir> continues it.

    python scripts/pretrain_shape_mpm.py --tokens $TBSHIFT_DATA/pretrain/nih14 --device cuda
    python scripts/pretrain_shape_mpm.py --tokens ... --resume outputs/runs/<id>_pretrain_shape_mpm
"""
import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from tbshift.features.shape_context import ShapeContextParams  # noqa: E402
from tbshift.models.shape_transformer import MaskedPointModel, ShapeEncoder  # noqa: E402
from tbshift.provenance import _git, new_run, write_json  # noqa: E402

N_BINS = ShapeContextParams().n_bins


class Tokens(Dataset):
    def __init__(self, root: Path, exclude: set[str]):
        self.arrays, self.index = [], []
        for d in sorted(x for x in root.glob("chunk_*") if (x / "meta.json").exists()):
            ids = np.load(d / "image_id.npy")
            a = np.load(d / "tokens.npy", mmap_mode="r")
            k = len(self.arrays)
            self.arrays.append(a)
            self.index += [(k, i) for i, img in enumerate(ids) if str(img) not in exclude]
        if not self.index:
            raise SystemExit(f"no token chunks under {root}")

    def __len__(self):
        return len(self.index)

    def __getitem__(self, j):
        k, i = self.index[j]
        return torch.from_numpy(np.asarray(self.arrays[k][i], dtype=np.float32))


def token_stats(ds: Tokens, rows: np.ndarray, n: int, seed: int):
    rng = np.random.default_rng(seed)
    pick = rng.choice(rows, min(n, len(rows)), replace=False)
    s = ss = 0.0
    m = 0
    for j in pick:
        a = ds[int(j)].numpy().astype(np.float64)
        s = s + a.sum(0); ss = ss + (a * a).sum(0); m += len(a)
    mu = s / m
    sd = np.sqrt(np.maximum(ss / m - mu * mu, 0.0))
    sd[sd < 1e-6] = 1.0
    return mu.astype(np.float32), sd.astype(np.float32)


def lr_at(epoch_f: float, base: float, warmup: int, total: int) -> float:
    if epoch_f < warmup:
        return base * epoch_f / warmup
    return 0.5 * base * (1 + math.cos(math.pi * (epoch_f - warmup) / max(total - warmup, 1)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", type=Path, required=True)
    ap.add_argument("--resume", type=Path)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--warmup", type=int, default=5)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=0.05)
    ap.add_argument("--mask-ratio", type=float, default=0.4)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--heads", type=int, default=4)
    ap.add_argument("--ff", type=int, default=256)
    ap.add_argument("--holdout", type=float, default=0.02)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    excl_f = args.tokens / "exclude.json"
    if not excl_f.exists():
        raise SystemExit(f"{excl_f} missing: run scripts/check_pretrain_overlap.py --write-exclude first")
    exclude = set(json.loads(excl_f.read_text()))
    ds = Tokens(args.tokens, exclude)
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(ds))
    n_val = max(1, int(args.holdout * len(ds)))
    val_rows, tr_rows = np.sort(perm[:n_val]), np.sort(perm[n_val:])
    device = torch.device(args.device)
    amp = device.type == "cuda"

    if args.resume:
        run = args.resume
        state = torch.load(run / "last.pt", map_location="cpu", weights_only=False)
        if state["config"] != {k: str(v) for k, v in vars(args).items() if k != "resume"}:
            raise SystemExit("--resume: configuration differs from the original run")
        mu, sd = state["mu"], state["sd"]
    else:
        cfg = {k: str(v) for k, v in vars(args).items() if k != "resume"}
        run = new_run("pretrain_shape_mpm", {**cfg, "n_images": len(ds), "n_excluded": len(exclude),
                                             "n_holdout": n_val})
        mu, sd = token_stats(ds, tr_rows, 20_000, args.seed)
        state = None

    d_in = ds[0].shape[-1]
    enc = ShapeEncoder(d_in, args.d_model, args.depth, args.heads, args.ff, dropout=0.0)
    model = MaskedPointModel(enc, N_BINS, d_dec=args.d_model, dec_depth=2, heads=args.heads,
                             mask_ratio=args.mask_ratio).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    start = 0
    if state is not None:
        model.load_state_dict(state["model"]); opt.load_state_dict(state["opt"])
        scaler.load_state_dict(state["scaler"]); start = state["epoch"] + 1
        torch.set_rng_state(state["rng"]); np.random.set_state(state["np_rng"])

    mu_t, sd_t = torch.from_numpy(mu).to(device), torch.from_numpy(sd).to(device)
    sub = lambda rows: torch.utils.data.Subset(ds, rows.tolist())
    gen = torch.Generator().manual_seed(args.seed)
    tr_dl = DataLoader(sub(tr_rows), batch_size=args.batch, shuffle=True, drop_last=True,
                       num_workers=args.workers, generator=gen, pin_memory=amp)
    va_dl = DataLoader(sub(val_rows), batch_size=args.batch, num_workers=args.workers)

    def step_loss(raw, g=None):
        raw = raw.to(device, non_blocking=True)
        with torch.autocast(device.type, dtype=torch.float16, enabled=amp):
            return model.loss((raw - mu_t) / sd_t, raw[..., :N_BINS], raw[..., N_BINS:N_BINS + 2],
                              raw[..., N_BINS + 2:N_BINS + 4], generator=g)

    log = open(run / "log.jsonl", "a")
    for epoch in range(start, args.epochs):
        model.train()
        tot, n = 0.0, 0
        for b, raw in enumerate(tr_dl):
            for g in opt.param_groups:
                g["lr"] = lr_at(epoch + b / len(tr_dl), args.lr, args.warmup, args.epochs)
            loss = step_loss(raw)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(opt); scaler.update()
            tot += float(loss) * len(raw); n += len(raw)
        model.eval()
        vg = torch.Generator(device=device).manual_seed(12345)        # same masks every epoch
        with torch.no_grad():
            vl = [float(step_loss(raw, vg)) * len(raw) for raw in va_dl]
        rec = {"epoch": epoch, "train_loss": tot / n, "holdout_loss": sum(vl) / len(val_rows),
               "lr": opt.param_groups[0]["lr"]}
        log.write(json.dumps(rec) + "\n"); log.flush()
        print(rec)
        ckpt = {"model": model.state_dict(), "opt": opt.state_dict(), "scaler": scaler.state_dict(),
                "epoch": epoch, "rng": torch.get_rng_state(), "np_rng": np.random.get_state(),
                "mu": mu, "sd": sd, "config": {k: str(v) for k, v in vars(args).items() if k != "resume"}}
        torch.save(ckpt, run / "last.tmp"); os.replace(run / "last.tmp", run / "last.pt")

    torch.save({"encoder": model.encoder.state_dict(), "mu": mu, "sd": sd,
                "arch": {"d_in": d_in, "d_model": args.d_model, "depth": args.depth, "heads": args.heads,
                         "ff": args.ff}}, run / "encoder.pt")
    write_json(run / "final.json", {"epochs": args.epochs, "git_commit": _git("rev-parse", "HEAD")})
    print(f"-> {run / 'encoder.pt'}")


if __name__ == "__main__":
    main()
