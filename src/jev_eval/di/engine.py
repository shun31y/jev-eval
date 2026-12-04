"""Decision Index (vision 0.3) engine for Jev-Vision checkpoints.

Plug into the official kit with::

    decision-index vision pipeline --dir work/vision \
        --engine jev_eval.di.engine:JevVisionEngine \
        --option model=IntelligenceLab/Jev-Vision-2B --out runs/di-vision/jev-vision-2b

Board rules honoured here:
* native prompt/readout of the model card (no prompt tuning; the row's
  ``prompt.readout`` prefix, which the kit's ``vllm-vl`` engine uses for stock
  VLMs, is *not* applied because the model has its own native readout);
* full option set, no truncation, no retries on wrong answers;
* images downscaled with the kit's own resize to <= 1,638,400 px and the
  processor's ~1 MP cap lifted to 1.6 MP (board rule: lift author caps up to 1.6 MP).
"""

from __future__ import annotations

import threading

from decision_index.engines.base import Engine, Unsupported
from decision_index.vision import images as di_img
from decision_index.vision.engines import answer, single_choice

from jev_eval.decider import MAX_OPTIONS, Decision, JevDecider
from jev_eval.media import DI_MAX_PIXELS

MAX_IMAGES = 4  # model-card input contract


class JevVisionEngine(Engine):
    name = "jev-vision"
    latency = "Single-request transformers forward (bs=1, CUDA-synchronised by .tolist()) including image load and preprocessing; excludes model loading."

    def __init__(self, model="IntelligenceLab/Jev-Vision-2B", revision=None, image_root=None, max_pixels=DI_MAX_PIXELS,
                 device="cuda", attn_implementation="sdpa", temperature=1.0, **options):
        super().__init__(**options)
        self.image_root = image_root
        self.max_pixels = max_pixels
        self.decider = JevDecider(model=model, revision=revision, device=device, attn_implementation=attn_implementation,
                                  max_pixels=max_pixels, temperature=temperature)
        self.model = model
        self._lock = threading.Lock()  # the kit may call from --workers threads; one GPU forward at a time
        self.provenance = {
            "kind": "jev-eval transformers (one forward, letter logits)",
            **self.decider.provenance,
            "max_pixels": max_pixels,
            "image_resize": "decision_index.vision.images.pil (kit resize, LANCZOS) to max_pixels, then the model's own processor with longest_edge=max_pixels",
            "readout_prefix_rows": "row prompt.readout ignored; model-native 'Answer:\\n' prefix used for every row",
            "options_in_image_rows": "criteria letters passed verbatim as option texts (A. A, B. B, ...)",
            "max_images": MAX_IMAGES,
        }

    def __call__(self, state, questions, images=(), prompt=None):
        key, q, keys = single_choice(questions)
        if len(images or ()) > MAX_IMAGES:
            raise Unsupported(f"Jev-Vision takes at most {MAX_IMAGES} images")
        if len(keys) > MAX_OPTIONS:
            raise Unsupported(f"Jev-Vision takes at most {MAX_OPTIONS} options")
        pil = [di_img.pil(p, self.image_root, self.max_pixels).convert("RGB") for p in images or ()]
        with self._lock:
            r = self.decider(Decision(state=state, question=q["instructions"], options=list(q["criteria"].values()), images=pil))
        choice = keys[r["answer_index"]]
        response = answer(key, keys, choice, r["probabilities"], self.model, {"input_tokens": r["prompt_tokens"]})
        raw = {
            "letter_logits": r["letter_logits"],
            "answer_mass": r["answer_mass"],
            "image_tokens": r["image_tokens"],
            "image_pixels": [im.width * im.height for im in pil],
        }
        return response, raw

    def warmup(self):
        pass

    def runtime(self):
        import torch
        import transformers

        return {"torch": torch.__version__, "transformers": transformers.__version__,
                "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "cpu"}
