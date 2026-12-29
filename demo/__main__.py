"""Start the local demo with `python -m demo`."""
from __future__ import annotations

import argparse
import os
import webbrowser
from threading import Thread


def main(*, open_browser: bool = False) -> None:
    parser = argparse.ArgumentParser(
        description="Run the local TM band demo.",
        epilog="For a one-shot prediction, use band_prediction_cli/run_prediction.py --batch.",
    )
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    parser.add_argument("--cpu-threads", type=int, default=min(4, os.cpu_count() or 1))
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--browser", action=argparse.BooleanOptionalAction, default=open_browser,
                        help="open the local demo in your browser")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("--port must be between 1 and 65535")
    if args.cpu_threads < 1:
        parser.error("--cpu-threads must be positive")
    os.environ["TM_DEMO_DEVICE"] = args.device
    os.environ["TM_DEMO_CPU_THREADS"] = str(args.cpu_threads)
    try:
        import uvicorn
    except ModuleNotFoundError as exc:
        if exc.name != "uvicorn":
            raise
        parser.error("Install the demo dependencies with: python -m pip install -r requirements-demo.txt")

    class DemoServer(uvicorn.Server):
        async def startup(self, sockets=None):
            await super().startup(sockets=sockets)
            if self.started and args.browser:
                url = f"http://127.0.0.1:{args.port}/?view=three-columns-2"
                Thread(target=webbrowser.open, args=(url,), daemon=True).start()

    DemoServer(uvicorn.Config(
        "demo.app:app", host="127.0.0.1", port=args.port,
        headers=[("Cache-Control", "no-cache")],
    )).run()


if __name__ == "__main__":
    main()
