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

register(
    "DJev-v10-step160",
    "DJev",
    "jev_eval.jevalkit_djev:DJevSystemOne",
    "snowicarus/diffusiongemma-26b-djev-v10-step160",
    "https://huggingface.co/snowicarus/diffusiongemma-26b-djev-v10-step160",
    options={"endpoint_env": "DJEV_ENDPOINT", "token_env": "DJEV_API_KEY"},
    transport="http",
    requirements="vLLM 0.34.0 serve + structured_diffusion/structured_server.py; DJEV_ENDPOINT (full /v1/systemone URL)",
)


def main():
    from jevalkit.cli import main as jeval_main

    return jeval_main(sys.argv[1:])


if __name__ == "__main__":
    sys.exit(main())
