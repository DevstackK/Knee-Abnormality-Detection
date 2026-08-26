#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MEGA="${MEGA_BIN:-mega-get}"
MEGA_URL="${1:-${MEGA_URL:-}}"
DATA_DIR="${2:-${RSNA_DATA_DIR:-$ROOT/data/raw}}"
LOCAL_MEGACMD="${MEGACMD_HOME:-$ROOT/../megacmd-local}"

if [[ -z "$MEGA_URL" ]]; then
  echo "Usage: MEGA_URL='https://mega.nz/...' $0" >&2
  echo "   or: $0 'https://mega.nz/...' [destination_dir]" >&2
  exit 2
fi

if ! command -v "$MEGA" >/dev/null 2>&1 && [[ -x "$LOCAL_MEGACMD/usr/bin/mega-get" ]]; then
  export PATH="$LOCAL_MEGACMD/usr/bin:$PATH"
  export LD_LIBRARY_PATH="$LOCAL_MEGACMD/opt/megacmd/lib:$LOCAL_MEGACMD/lib/aarch64-linux-gnu:${LD_LIBRARY_PATH:-}"
fi

if ! command -v "$MEGA" >/dev/null 2>&1; then
  echo "Missing MEGA command: $MEGA" >&2
  echo "Install MEGAcmd, then retry. On Ubuntu/Debian, download it from https://mega.io/cmd" >&2
  echo "Or extract MEGAcmd to $LOCAL_MEGACMD." >&2
  echo "You can also set MEGA_BIN=/path/to/mega-get if it is installed elsewhere." >&2
  exit 127
fi

mkdir -p "$DATA_DIR"

echo "Downloading MEGA data to: $DATA_DIR"
"$MEGA" "$MEGA_URL" "$DATA_DIR"

echo "Done."
