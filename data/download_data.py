from __future__ import annotations

import argparse
import subprocess
from pathlib import Path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Télécharge le jeu Moroccan Zellige depuis Kaggle vers archive/moroccan-zellige."
    )
    parser.add_argument("--output", default="archive/moroccan-zellige")
    args = parser.parse_args()

    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    command = [
        "kaggle",
        "datasets",
        "download",
        "-d",
        "anassiguedmi/moroccan-zellige",
        "-p",
        str(output),
        "--unzip",
    ]
    subprocess.run(command, check=True)
    print(f"Downloaded and extracted to {output}")


if __name__ == "__main__":
    main()
