"""Run Computational Methods in Automation — Phase 10."""

from pathlib import Path
import subprocess
import sys


def main() -> None:
    root = Path(__file__).resolve().parent
    subprocess.run(
        [
            sys.executable,
            str(
                root
                / "experiments"
                / "multi_criteria_decision_analysis.py"
            ),
        ],
        cwd=root,
        check=True,
    )


if __name__ == "__main__":
    main()
