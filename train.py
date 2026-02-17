from __future__ import annotations

import sys
from pathlib import Path


def main() -> None:
    # Ensure repo root is on sys.path so `import src...` works on Windows regardless of cwd.
    repo_root = Path(__file__).resolve().parent
    if str(repo_root) not in sys.path:
        sys.path.insert(0, str(repo_root))

    from src.train import main as train_main

    train_main()


if __name__ == "__main__":
    main()

