"""JevalKit adapter for Jev-Vision checkpoints (JevalKit @ 778e277 has none).

Used through ``python -m jev_eval.jevalkit_cli run --model Jev-Vision-2B ...``, which
registers this adapter and then hands over to JevalKit's own CLI, so data
preparation, request execution, failure accounting and scoring are JevalKit's.

Native interface reproduced here (same as ``jev_eval.vdb``): model-card prompt,
one forward per question, letter-logit softmax; Noul rendered as Yes/No; Score
levels in order; videos as 16 uniformly sampled frames through the Qwen3-VL
video path with the qwen-vl-utils per-frame cap.
"""

from __future__ import annotations

from jevalkit.models._utils import render_criteria
from jevalkit.models.base import NativeRuntime
from jevalkit.models.media import state_parts
from jevalkit.schema import Unsupported, candidates, native_answer

from jev_eval.decider import MAX_OPTIONS, Decision, JevDecider
from jev_eval.media import load_image, load_video

MAX_IMAGES = 4
NOUL_OPTIONS = {"true": "Yes", "false": "No"}


class JevVisionJK(NativeRuntime):
    modalities = frozenset({"text", "image", "video"})

    def __init__(self, model, num_frames=16, max_pixels=None, video_cap_pixels_per_frame=True, **options):
        super().__init__(model, **options)
        self.num_frames = int(num_frames)
        self.max_pixels = max_pixels
        self.engine = JevDecider(model=str(self.folder), device=self.device, max_pixels=max_pixels,
                                 video_cap_pixels_per_frame=bool(video_cap_pixels_per_frame))
        self.info.update(
            prompt="IntelligenceLab/Jev-Vision-2B model card; thinking off; 'Answer:\\n' prefix",
            readout="softmax over next-token logits of the declared letters (bf16 forward)",
            noul_rendering="options ['Yes', 'No'] -> true/false",
            score_rendering="criteria levels in their given order",
            video=f"{self.num_frames} uniform frames (PyAV), Qwen3-VL video input, cap_pixels_per_frame={bool(video_cap_pixels_per_frame)}",
            image_max_pixels=max_pixels or "processor native",
            max_images=MAX_IMAGES,
            max_options=MAX_OPTIONS,
            execution="one forward per question; shared-state media decoded once per request",
        )

    def predict(self, request, *, media_root=None, assets=None):
        text, image_paths, video_paths = state_parts(request["state"], media_root)
        if len(image_paths) > MAX_IMAGES:
            raise Unsupported(f"Jev-Vision takes at most {MAX_IMAGES} images")
        questions = render_criteria(request["questions"])
        for q in questions.values():
            if q["type"] != "noul" and len(candidates(q)) > MAX_OPTIONS:
                raise Unsupported(f"Jev-Vision takes at most {MAX_OPTIONS} options; no candidates were removed")
        images = [load_image(p, max_pixels=self.max_pixels) for p in image_paths]
        videos = [load_video(p, num_frames=self.num_frames, max_pixels=self.max_pixels) for p in video_paths]
        answers = {}
        for qid, q in questions.items():
            if q["type"] == "noul":
                keys = list(NOUL_OPTIONS)
                texts = [NOUL_OPTIONS[k] for k in keys]
            else:
                cand = candidates(q)  # choice: criteria mapping; score: {"0": level0, ...} in order
                keys, texts = list(cand), [str(v) for v in cand.values()]
            r = self.engine(Decision(state=text, question=q["instructions"], options=texts, images=images, videos=videos))
            answers[qid] = native_answer(request["questions"][qid], dict(zip(keys, r["probabilities"])))
        return {"answers": answers}
