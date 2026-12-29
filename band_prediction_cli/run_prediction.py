"""Launch the interactive TM demo or run a one-shot prediction with --batch."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

if __name__ == "__main__":
    batch_options = {"--batch", "--vector-file", "--fem", "--basis-method",
                     "--no-cache", "--output-dir", "--show", "--no-show"}
    options = {arg.split("=", 1)[0] for arg in sys.argv[1:]}
    if options & batch_options:
        from examples.forward_tm import main

        sys.argv[1:] = [arg for arg in sys.argv[1:] if arg != "--batch"]
        main()
    else:
        from demo.__main__ import main

        main(open_browser=True)
