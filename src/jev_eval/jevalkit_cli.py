"""Run JevalKit's own CLI with Jev-Vision checkpoints registered.

    python -m jev_eval.jevalkit_cli list models
    python -m jev_eval.jevalkit_cli run --model Jev-Vision-2B --data VisualDecisionBench_Image \
        --root work/jevalkit --output runs/jevalkit/jev-vision-2b
"""

import sys

from jevalkit.config import register

for size in ("0.8B", "2B"):
    register(
        "Jev-Vision-" + size,
        "Jev-Vision",
        "jev_eval.jevalkit_adapter:JevVisionJK",
        "IntelligenceLab/Jev-Vision-" + size,
        "https://huggingface.co/IntelligenceLab/Jev-Vision-" + size,
        requirements="jevalkit[hf]; jev-eval (this repo); transformers 5.20.1",
    )


def main():
    from jevalkit.cli import main as jeval_main

    return jeval_main(sys.argv[1:])


if __name__ == "__main__":
    sys.exit(main())
