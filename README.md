# jev-eval

Quantitative evaluation harness for Jev-style visual decision models on two benchmarks:

| Benchmark | What | How it is run here |
|---|---|---|
| **Decision Index Vision** (public, edition 0.3) — [leaderboard](https://huggingface.co/spaces/multimodalart/jev-decision-index) | 11 public vision benchmarks (CV-Bench, BLINK, RealWorldQA, CharXiv, InfographicVQA, Mind2Web, Winoground, KIE, Hateful Memes, R-Bench-M, MMMU-Pro vision), 12,210 lettered multiple-choice rows, chance-corrected weighted index | Official kit [`apolinario/decision-index`](https://github.com/apolinario/decision-index) @ `25c6ec7`, with a Jev engine plugged in (`jev_eval.di.engine:JevVisionEngine`) |
| **VisualDecisionBench** — [dataset](https://huggingface.co/datasets/Valen-Team/VisualDecisionBench) | 9,143 Choice / Noul / Score questions over 1,696 shared image & video states | `jev-eval vdb` (this repo), following the dataset card's protocol |

Baseline model: [`IntelligenceLab/Jev-Vision-2B`](https://huggingface.co/IntelligenceLab/Jev-Vision-2B) (Qwen3.5-2B full fine-tune).

## Install

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install --index-url https://download.pytorch.org/whl/cu128 torch torchvision   # Blackwell needs cu128+
uv pip install -e '.[di,dev]'
# optional, faster Gated DeltaNet kernels: flash-linear-attention, causal-conv1d
pytest -q
```

## How the model is queried

`jev_eval.decider.JevDecider` reproduces the model card's direct-inference recipe exactly:
system prompt, `Context: <json state>`, `Question:`, lettered catalog `A. … B. …`,
`Answer with one option letter only.`, thinking disabled, assistant prefix `Answer:\n`,
and one forward pass whose next-token logits over the declared letters are softmaxed into option probabilities.
`answer_mass` (share of vocabulary mass on the declared letters) is logged per question.

## VisualDecisionBench

```bash
jev-eval vdb download --root data/VisualDecisionBench        # ~630 MB, every media sha256 verified
jev-eval vdb run --root data/VisualDecisionBench --out runs/vdb/jev-vision-2b
jev-eval vdb run ... --limit-states 2                         # smoke test
jev-eval vdb score --out runs/vdb/jev-vision-2b               # rescore results.jsonl
```

Protocol (dataset card) and the choices made where the card leaves room:

| Item | Setting |
|---|---|
| Choice | original option order, criteria texts as options; probabilities mapped back to criteria keys |
| Noul | options `Yes` / `No` → `true` / `false` |
| Score | ordered levels in their given order (never shuffled), keys `"0"…` |
| State text | text parts of the shared-state message as `Context` (videos have none → `""`) |
| Video | **16 uniformly sampled frames** (segment centres, PyAV), passed as a Qwen3-VL video with real-fps timestamps and the qwen-vl-utils per-frame pixel cap (`cap_pixels_per_frame=True`, explicit because transformers 5.20 defaults to uncapped; `--no-video-frame-cap` to disable). The model card's contract is 0–4 images; `--video-as images` instead feeds 4 of the frames as an image sequence for an in-contract ablation |
| Images | processor-native budget (~1 MP); `--max-pixels` to change |
| Inference | one forward per question, bs=1; media decoded once per shared state |
| Accuracy | argmax on **hard-label** questions only (8,843 combined); errors count as wrong; ties broken by the lexically smallest key (JevalKit rule — bf16 letter logits give exact ties on ~4% of image questions) |
| Probabilistic | NLL and Brier on all targets (incl. 300 soft AVA Score labels); Score: expected-level MAE and RPS; Noul: macro F1 |

Outputs in `runs/vdb/<name>/`: `results.jsonl` (per question: probabilities, target, answer mass, token counts, latency), `environment.json` (model revision, protocol, versions), `scores.json` (per `subset/type`, per subset, `all/type`, `all`).

### Official JevalKit path

The VisualDecisionBench leaderboard ([JevalKit-Leaderboard](https://huggingface.co/spaces/Valen-Team/JevalKit-Leaderboard)) is produced by [JevalKit](https://github.com/Valen-Team/JevalKit), which has no Jev-Vision adapter. `jev_eval.jevalkit_adapter:JevVisionJK` provides one (same inference as above), and `jev_eval.jevalkit_cli` registers `Jev-Vision-2B` / `Jev-Vision-0.8B` and then runs JevalKit's own CLI, so data preparation, failure accounting and scoring are JevalKit's:

```bash
uv venv --python 3.12 .venv-jevalkit
uv pip install --python .venv-jevalkit/bin/python --index-url https://download.pytorch.org/whl/cu128 torch torchvision
uv pip install --python .venv-jevalkit/bin/python "jevalkit[hf,data] @ git+https://github.com/Valen-Team/JevalKit@778e277bdd8f18988b85b088c04d308fb5ec14c1" transformers==5.20.1 tqdm av
uv pip install --python .venv-jevalkit/bin/python --no-deps -e .
J=".venv-jevalkit/bin/python -m jev_eval.jevalkit_cli"
$J prepare VisualDecisionBench --root work/jevalkit --source data/VisualDecisionBench
$J run --model Jev-Vision-2B --data VisualDecisionBench_Image VisualDecisionBench_Video --root work/jevalkit --output runs/jevalkit/jev-vision-2b
```

Checked on the image subset: the prepared `VisualDecisionBench_Image` hash equals the leaderboard's `dataset_sha256` (`4db5a36b…`), predictions match `jev-eval vdb run` to <1e-7, and all metrics (accuracy, NLL, Brier, ECE, MAE, RPS) agree with `jev-eval vdb score`.

### Other models through JevalKit: DJev

`DJev-v10-step160` ([snowicarus/diffusiongemma-26b-djev-v10-step160](https://huggingface.co/snowicarus/diffusiongemma-26b-djev-v10-step160), DiffusionGemma-26B-A4B) is registered by `jev_eval.jevalkit_cli` with `jev_eval.jevalkit_djev:DJevSystemOne`, a JevalKit HTTP adapter for a Jev `/v1/systemone` endpoint. The card's own Turbo-dLLM runtime is not public, so it is served with vLLM v0.34.0 and the structured-read example server of vLLM PR #57250 (`scripts/serve_djev.sh`, canvas 64, localhost only) at the card's operating point `think=0, samples=4`. Whole shared-state requests are sent; the server chunks questions over the canvas. Videos are sent as 16 uniform frames in the `images` array (no native video path; the fine-tune is text-only), so image/video results are outside the card's evaluated setting.

```bash
uv python install 3.12   # vLLM's Triton needs Python headers; the system python3.12 has none
uv venv --python "$(uv python find --python-preference only-managed 3.12)" .venv-vllm
uv pip install --python .venv-vllm/bin/python vllm==0.34.0 pybase64
CUDA_VISIBLE_DEVICES=0 scripts/serve_djev.sh
DJEV_ENDPOINT=http://127.0.0.1:8011/v1/systemone $J run --model DJev-v10-step160 \
  --data VisualDecisionBench_Image VisualDecisionBench_Video --root work/jevalkit --output runs/jevalkit/djev-v10-step160
```

### Other models through JevalKit: Intern-Decision-2B

Images use JevalKit's own `Intern-Decision-2B` adapter (author `inference.py`, one forward). JevalKit needs the checkpoint as real files, not HF-cache symlinks, so download with `hf download internlm/Intern-Decision-2B --local-dir /mnt/ssd2/shun/models/Intern-Decision-2B`. With transformers 5.20.1 (the author pins 5.14.1, which runs ~30x slower here) the image result reproduces the leaderboard exactly (accuracy 0.7647, choice 0.789 / noul 0.753 / score 0.520).

The official adapter marks video unsupported. `Intern-Decision-2B-frames` (`jev_eval.jevalkit_intern:InternDecisionFrames`) is an extension that sends 8 uniform frames (≤ 0.4 MP each) as images and splits states with more than 16 questions into consecutive requests. Its video numbers are therefore not comparable to 16-frame runs or to an official result.

```bash
$J run --model Intern-Decision-2B --data VisualDecisionBench_Image --root work/jevalkit \
  --output runs/jevalkit/intern-decision-2b --option model=/mnt/ssd2/shun/models/Intern-Decision-2B
$J run --model Intern-Decision-2B-frames --data VisualDecisionBench_Video --root work/jevalkit \
  --output runs/jevalkit/intern-decision-2b --option model=/mnt/ssd2/shun/models/Intern-Decision-2B
```

Model checkpoints are kept on SSD: set `HF_HUB_CACHE=/mnt/ssd2/shun/hf-cache/hub` (or your own) for every command.

## Decision Index Vision

```bash
hf auth login                      # Winoground is gated: accept its terms on the Hub first
export DECISION_INDEX_FONT=/path/to/Arial\ Bold.ttf   # for byte-identical Mind2Web rows (see below)
CUDA_VISIBLE_DEVICES=0 scripts/run_di_vision.sh IntelligenceLab/Jev-Vision-2B
LIMIT=20 scripts/run_di_vision.sh                     # smoke test
```

The script rebuilds the public suite from the pinned sources (the suite is not redistributable), verifies it, then runs `decision-index vision pipeline` with the Jev engine. Scores land in `runs/di-vision/<name>/vision-scores.json`; `public_vision_index` is the board's public index. The board's **Full** score also includes a private half that only the maintainers can run.

Board rules and how the engine follows them:

* **Native prompt/readout, no prompt tuning.** The Jev card prompt is used for every row. The row-level `readout` prefix (`The answer is (` for R-Bench-M / MMMU-Pro), which the kit's `vllm-vl` engine applies to stock VLMs, is not applied.
* **Image budget 1.6 MP.** Images are resized with the kit's own resizer to ≤ 1,638,400 px and the processor's ~1 MP author cap is lifted to 1.6 MP, as the board requires.
* MMMU-Pro vision rows have their options inside the image; the letters are passed as option texts (`A. A`, …).
* At most 4 images per row (model contract); BLINK uses at most 4, so no row is affected.
* **Byte-identical suite.** Build with **Pillow 12.3.0** (Pillow 13 re-encodes the >4096 px InfographicVQA/CORD images differently) and **macOS Arial Bold** (`/System/Library/Fonts/Supplemental/Arial Bold.ttf`, copied from a Mac; not redistributed here) for the Mind2Web box labels. With both, all 12 source sets verify. A separate build venv keeps Pillow pinned without touching the eval env:
  `uv venv .venv-build && uv pip install --python .venv-build/bin/python pillow==12.3.0 "decision-index[vision] @ git+https://github.com/apolinario/decision-index@25c6ec7b6b5f44a216c63c3a700de3a9c6d6699d"`
  Without Arial Bold, `vision verify` flags Mind2Web and the script continues with `--no-verify`; note this next to the scores.

## Comparing runs

```bash
jev-eval report runs/vdb/* runs/di-vision/*     # markdown tables
```

## Caveats

* **Contamination**: the Jev-Vision-2B card states that Mind2Web-derived rows were in its training data, so treat its Decision Index Mind2Web score as in-distribution, not generalization.
* Video input with 16 frames is outside the card's documented 0–4 image contract (see `--video-as`).
* Latency figures are from transformers bs=1 and not comparable to the board's vLLM / hosted-API timings.
