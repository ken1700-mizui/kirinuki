#!/bin/bash
cd "$(dirname "$0")" || exit 1
if ! python3 -c 'import sys; sys.exit(sys.version_info < (3, 10))' 2>/dev/null; then
  echo "Python 3.10 以上が必要です。 https://www.python.org/downloads/ から入れてください。"
  read -r -p "Enterキーで閉じます。"
  exit 1
fi
[ -x .venv/bin/python ] || python3 -m venv .venv
echo "部品を確かめています。初回は数分かかります。"
if ! .venv/bin/python -m pip install -q --disable-pip-version-check -r requirements.txt; then
  echo "部品を入れられませんでした。インターネット接続を確かめて、もう一度開いてください。"
  read -r -p "Enterキーで閉じます。"
  exit 1
fi
.venv/bin/python -m kirinuki
