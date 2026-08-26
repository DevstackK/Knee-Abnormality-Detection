#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
MEGA_PUT="${MEGA_PUT_BIN:-mega-put}"
MEGA_MKDIR="${MEGA_MKDIR_BIN:-mega-mkdir}"
MEGA_WHOAMI="${MEGA_WHOAMI_BIN:-mega-whoami}"
LOCAL_MEGACMD="${MEGACMD_HOME:-$ROOT/../megacmd-local}"

SOURCE_PATH="${1:-${RSNA_UPLOAD_SOURCE:-$ROOT/data/raw}}"
REMOTE_PATH="${2:-${MEGA_REMOTE_PATH:-/rsna-knee-data}}"

if ! command -v "$MEGA_PUT" >/dev/null 2>&1 && [[ -x "$LOCAL_MEGACMD/usr/bin/mega-put" ]]; then
  export PATH="$LOCAL_MEGACMD/usr/bin:$PATH"
  export LD_LIBRARY_PATH="$LOCAL_MEGACMD/opt/megacmd/lib:$LOCAL_MEGACMD/lib/aarch64-linux-gnu:${LD_LIBRARY_PATH:-}"
fi

for cmd in "$MEGA_PUT" "$MEGA_MKDIR" "$MEGA_WHOAMI"; do
  if ! command -v "$cmd" >/dev/null 2>&1; then
    echo "Missing MEGA command: $cmd" >&2
    echo "Install MEGAcmd or extract it to $LOCAL_MEGACMD." >&2
    exit 127
  fi
done

if [[ "$REMOTE_PATH" == https://mega.nz/* ]]; then
  echo "MEGAcmd uploads require a writable remote path in a logged-in account, not a public folder URL." >&2
  echo "Log in with mega-login, then use a remote path such as /rsna-knee-data." >&2
  exit 2
fi

if [[ ! -e "$SOURCE_PATH" ]]; then
  echo "Source path does not exist: $SOURCE_PATH" >&2
  exit 2
fi

"$MEGA_WHOAMI" >/dev/null
"$MEGA_MKDIR" -p "$REMOTE_PATH"

echo "Uploading $SOURCE_PATH to MEGA:$REMOTE_PATH"
"$MEGA_PUT" -c "$SOURCE_PATH" "$REMOTE_PATH"

echo "Done."
