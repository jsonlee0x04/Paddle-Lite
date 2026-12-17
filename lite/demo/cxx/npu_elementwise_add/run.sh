#!/usr/bin/env bash
set -euo pipefail

DEMO_DIR=$(cd "$(dirname "$0")" && pwd -P)
ROOT=$(cd "$DEMO_DIR/../../../.." && pwd -P)
REPO_ROOT=$(cd "$ROOT/.." && pwd -P)
export HOLO_NPU_ROOT="${HOLO_NPU_ROOT:-$REPO_ROOT}"
export HOLO_QEMU="${HOLO_QEMU:-qemu-riscv64}"
export HOLO_DEVICE_BIN="${HOLO_DEVICE_BIN:-$HOLO_NPU_ROOT/torch_npu/bin/device_torch_npu_vec_add}"

if [[ ! -x "$HOLO_DEVICE_BIN" ]]; then
  echo "Missing guest ELF: $HOLO_DEVICE_BIN" >&2
  echo "Run: make -C \$HOLO_NPU_ROOT/torch_npu device" >&2
  exit 1
fi

BIN="$DEMO_DIR/npu_elementwise_add"
if [[ ! -x "$BIN" ]]; then
  bash "$DEMO_DIR/build.sh"
fi

echo "HOLO_DEVICE_BIN=$HOLO_DEVICE_BIN"
echo "HOLO_QEMU=$HOLO_QEMU"
exec "$BIN"
