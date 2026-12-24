#!/bin/bash
cd "$(dirname "$0")" || exit 1
stop() { printf '%s\n' "$@"; read -r -p "Enterキーで閉じます。"; exit 1; }
# Intel版のMacでは、3.14用の部品がまだない
ok='import sys, platform; top = (3, 13) if sys.platform == "darwin" and platform.machine() == "x86_64" else (3, 14); sys.exit(not (3, 10) <= sys.version_info[:2] <= top)'
PY=""
for p in python3.13 python3.14 python3.12 python3.11 python3.10 python3; do
  if "$p" -c "$ok" 2>/dev/null; then PY="$p"; break; fi
done
[ -n "$PY" ] || stop "Python 3.10 から 3.13 が必要です。3.15 ではまだ動きません。" "https://www.python.org/downloads/release/python-31317/ の macOS installer を入れてください。"
echo "部品を確かめています。初回は数分かかります。"
.venv/bin/python -c "import pip; $ok" 2>/dev/null || "$PY" -m venv --clear .venv
.venv/bin/python -m pip install -q --disable-pip-version-check -r requirements.txt ||
  stop "部品を入れられませんでした。インターネット接続と空き容量を確かめて、もう一度開いてください。" "直らないときは、上に出ている文をそのまま伝えてください。"
.venv/bin/python -m kirinuki
