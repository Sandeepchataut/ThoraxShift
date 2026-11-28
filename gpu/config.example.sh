# Copy this file to gpu/config.sh (cp gpu/config.example.sh gpu/config.sh) and edit the paths there.
# gpu/config.sh is ignored by git, so editing it does not count as changing the code.
# All paths must be on a disk with enough free space (see GPU_RUN.md, "Disk space").

# Evaluation data (Shenzhen, Montgomery, TBX11K): raw downloads, prepared images, masks, manifests.
export TBSHIFT_DATA="$HOME/thoraxshift_data"

# Run directories (results). This is what you send back at the end.
export TBSHIFT_RUNS="$HOME/thoraxshift_runs"

# Where the NIH ChestX-ray14 collection is (or will be downloaded to). On Kaggle use /kaggle/input/data.
export NIH_DIR="$HOME/nih_chestxray14"

# Shape tokens built from NIH ChestX-ray14 (step 3 writes here; ~6 GB).
export PRETRAIN_TOKENS="$TBSHIFT_DATA/pretrain/nih14"

export DEVICE="cuda"
