"""Run the repository's TM band-prediction CLI with the bundled assets."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from examples.forward_tm import main


if __name__ == "__main__":
    main(show_default=True)
