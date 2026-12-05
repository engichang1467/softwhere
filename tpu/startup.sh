#!/usr/bin/env bash
#
# GCE startup script for SoftWhere TPU v6e VMs (Spot and FLEX_START).
# - Idempotently formats (if empty) and mounts the persistent Hyperdisk at /mnt/data
# - Installs tmux + uv (caching Python, wheels, and tools on /mnt/data)
# - Installs isolated `tpu-top` and `tpu-info` via `uv tool` (kept separate from
#   TorchTPU's .venv so tpu-top's jax dependency never conflicts with torch-tpu)
# - Syncs /mnt/data/softwhere/.venv with `uv sync --extra tpu` if repo is present

set -euo pipefail

DATA_DEV="/dev/disk/by-id/google-data-disk"
MOUNT_DIR="/mnt/data"

echo "==> [softwhere startup] Configuring persistent storage"
if [[ -b "$DATA_DEV" ]]; then
  if [[ -z "$(sudo blkid "$DATA_DEV" || true)" ]]; then
    echo "    formatting $DATA_DEV as ext4"
    sudo mkfs.ext4 -m 0 -E lazy_itable_init=0,lazy_journal_init=0,discard "$DATA_DEV"
  fi
  sudo mkdir -p "$MOUNT_DIR"
  if ! mountpoint -q "$MOUNT_DIR"; then
    sudo mount -o discard,defaults "$DATA_DEV" "$MOUNT_DIR"
  fi
  sudo chmod a+w "$MOUNT_DIR"
else
  echo "    no attached Hyperdisk at $DATA_DEV; using local directory $MOUNT_DIR"
  sudo mkdir -p "$MOUNT_DIR"
  sudo chmod a+w "$MOUNT_DIR"
fi

mkdir -p "$MOUNT_DIR/bin" "$MOUNT_DIR/uv-cache" "$MOUNT_DIR/uv-tools" "$MOUNT_DIR/uv-python" "$MOUNT_DIR/hf-cache"

echo "==> [softwhere startup] Installing base system tools (tmux, make, git, curl, unzip, libtcmalloc-minimal4)"
if ! command -v tmux >/dev/null 2>&1 || ! command -v make >/dev/null 2>&1 || ! command -v git >/dev/null 2>&1 || ! command -v unzip >/dev/null 2>&1 || [[ ! -f /usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4 ]]; then
  sudo apt-get update -qq
  sudo DEBIAN_FRONTEND=noninteractive apt-get install -y -qq tmux make git curl unzip libtcmalloc-minimal4
fi

export PATH="$MOUNT_DIR/bin:$PATH"
export UV_CACHE_DIR="$MOUNT_DIR/uv-cache"
export UV_TOOL_DIR="$MOUNT_DIR/uv-tools"
export UV_TOOL_BIN_DIR="$MOUNT_DIR/bin"
export UV_PYTHON_INSTALL_DIR="$MOUNT_DIR/uv-python"
export HF_HOME="$MOUNT_DIR/hf-cache"

if [[ ! -x "$MOUNT_DIR/bin/uv" ]]; then
  echo "==> [softwhere startup] Installing uv into $MOUNT_DIR/bin"
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$MOUNT_DIR/bin" sh
fi

sudo tee /etc/profile.d/softwhere-uv.sh >/dev/null <<'PROFILE'
export PATH="/mnt/data/bin:$PATH"
export UV_CACHE_DIR="/mnt/data/uv-cache"
export UV_TOOL_DIR="/mnt/data/uv-tools"
export UV_TOOL_BIN_DIR="/mnt/data/bin"
export UV_PYTHON_INSTALL_DIR="/mnt/data/uv-python"
export HF_HOME="/mnt/data/hf-cache"
if [[ -f /usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4 ]]; then
  export LD_PRELOAD="/usr/lib/x86_64-linux-gnu/libtcmalloc_minimal.so.4"
fi
if [[ -n "${HOME:-}" && ! -f "${HOME}/.netrc" && -f /mnt/data/.wandb_netrc ]]; then
  cp /mnt/data/.wandb_netrc "${HOME}/.netrc"
  chmod 600 "${HOME}/.netrc"
fi
PROFILE
sudo chmod 644 /etc/profile.d/softwhere-uv.sh

echo "==> [softwhere startup] Installing isolated tpu-top and tpu-info via uv tool"
if [[ ! -x "$MOUNT_DIR/bin/tpu-top" ]]; then
  uv tool install --python 3.12 tpu-top || echo "WARN: tpu-top install failed; retry manually with 'uv tool install --python 3.12 tpu-top'"
fi
if [[ ! -x "$MOUNT_DIR/bin/tpu-info" ]]; then
  uv tool install --python 3.12 tpu-info || echo "WARN: tpu-info install failed; retry manually with 'uv tool install --python 3.12 tpu-info'"
fi

# startup.sh runs as root; allow regular SSH users to reuse shared uv/hf caches
sudo chmod -R a+rwX "$MOUNT_DIR/uv-cache" "$MOUNT_DIR/uv-tools" "$MOUNT_DIR/uv-python" "$MOUNT_DIR/hf-cache" "$MOUNT_DIR/bin"

if [[ -f "$MOUNT_DIR/softwhere/pyproject.toml" ]]; then
  echo "==> [softwhere startup] Syncing TorchTPU environment in $MOUNT_DIR/softwhere"
  (
    cd "$MOUNT_DIR/softwhere"
    if [[ -f uv.lock ]]; then
      uv sync --frozen --python 3.12 --extra tpu
    else
      uv sync --python 3.12 --extra tpu
    fi
  )
fi

echo "==> [softwhere startup] Done. Verify with: tpu-info && cd /mnt/data/softwhere && make verify-tpu"
