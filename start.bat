@echo off
chcp 65001 >nul
cd /d "%~dp0"
where py >nul 2>nul && (set "PY=py -3") || (set "PY=python")
%PY% -c "import sys; sys.exit(sys.version_info < (3, 10))" >nul 2>nul
if errorlevel 1 (
  echo Python 3.10 以上が必要です。 https://www.python.org/downloads/ から入れてください。
  echo 入れるときに「Add python.exe to PATH」にチェックを入れてください。
  pause
  exit /b 1
)
if not exist ".venv\Scripts\python.exe" %PY% -m venv .venv
echo 部品を確かめています。初回は数分かかります。
".venv\Scripts\python.exe" -m pip install -q --disable-pip-version-check -r requirements.txt
if errorlevel 1 (
  echo 部品を入れられませんでした。インターネット接続を確かめて、もう一度開いてください。
  pause
  exit /b 1
)
".venv\Scripts\python.exe" -m kirinuki
pause
