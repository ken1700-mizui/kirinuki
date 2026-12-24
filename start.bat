@echo off
chcp 65001 >nul
cd /d "%~dp0"
set "PY="
for %%V in (3.13 3.14 3.12 3.11 3.10) do if not defined PY (
  py -%%V -c "import sys" >nul 2>nul && set "PY=py -%%V"
)
if not defined PY (
  python -c "import sys; sys.exit(not (3, 10) <= sys.version_info[:2] <= (3, 14))" >nul 2>nul && set "PY=python"
)
if not defined PY goto nopython
echo 部品を確かめています。初回は数分かかります。
".venv\Scripts\python.exe" -c "import sys, pip; sys.exit(not (3, 10) <= sys.version_info[:2] <= (3, 14))" >nul 2>nul
if errorlevel 1 %PY% -m venv --clear .venv
".venv\Scripts\python.exe" -m pip install -q --disable-pip-version-check -r requirements.txt
if errorlevel 1 goto failed
".venv\Scripts\python.exe" -m kirinuki
pause
exit /b 0
:nopython
echo Python 3.10 から 3.14 が必要です。3.15 ではまだ動きません。
echo https://www.python.org/downloads/release/python-31317/ の Windows installer (64-bit) を入れてください。
echo 入れるときに「Add python.exe to PATH」にチェックを入れてください。
pause
exit /b 1
:failed
echo 部品を入れられませんでした。インターネット接続と空き容量を確かめて、もう一度開いてください。
echo 直らないときは、上に出ている文をそのまま伝えてください。
pause
exit /b 1
