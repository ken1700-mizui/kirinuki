from __future__ import annotations

import logging
import socket
import threading
import webbrowser
from pathlib import Path

import uvicorn

from .server import create_app


def main() -> None:
    logging.basicConfig(level=logging.WARNING)
    root = Path(__file__).resolve().parent.parent / "data"
    port = 8790
    with socket.socket() as s:
        if s.connect_ex(("127.0.0.1", port)) == 0:
            print("アプリはもう動いているようです。画面を開きます。")
            webbrowser.open(f"http://127.0.0.1:{port}")
            return
    print(f"切り抜き下書きAIを開きます： http://127.0.0.1:{port}")
    print("終わるときは、この黒い画面を閉じてください。")
    threading.Timer(1.5, webbrowser.open, [f"http://127.0.0.1:{port}"]).start()
    uvicorn.run(create_app(root), host="127.0.0.1", port=port, log_level="warning")


if __name__ == "__main__":
    main()
