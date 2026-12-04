"""Video extension of JevalKit's Intern-Decision adapter.

JevalKit's ``InternDecision`` marks every video request unsupported (no native video
input) and rejects requests with more than 16 questions, so the official path scores
VisualDecisionBench_Video as 0% coverage. This variant keeps the author's engine and
prompt unchanged and only adapts the transport, following the model card's own
"frames as images" example:

* each video becomes ``num_frames`` (default 8, the release's image limit) uniformly
  sampled frames, written as PNGs and passed in order as ``images``;
* frames are downscaled to ``frame_max_pixels`` (default 401,408 px ≈ 392 vision
  tokens) so 8 frames + text stay inside the release's 8,192-token input limit;
* a state with more than 16 questions is sent as consecutive requests of <=16
  questions over the same frames (question order kept).

Image-only requests go through the official adapter unchanged.
"""

from __future__ import annotations

import copy
import tempfile
from pathlib import Path

from jevalkit.models.intern_decision import InternDecision
from jevalkit.models.media import state_parts
from jevalkit.schema import Unsupported

from jev_eval.media import load_video

MAX_QUESTIONS = 16


class InternDecisionFrames(InternDecision):
    modalities = frozenset({"text", "image", "video"})

    def __init__(self, model, num_frames=8, frame_max_pixels=401_408, **options):
        super().__init__(model, **options)
        self.num_frames, self.frame_max_pixels = int(num_frames), int(frame_max_pixels)
        self.info.update(
            video=f"{self.num_frames} uniform frames as PNG images (<= {self.frame_max_pixels} px each); not a native video path",
            question_chunking=f"states with >{MAX_QUESTIONS} questions sent as consecutive <= {MAX_QUESTIONS}-question requests",
        )

    def predict(self, request, *, media_root=None, assets=None):
        text, images, videos = state_parts(request["state"], media_root)
        if not videos and len(request["questions"]) <= MAX_QUESTIONS:
            return super().predict(request, media_root=media_root, assets=assets)
        if images and videos:
            raise Unsupported("mixed image + video states are not handled by this extension")
        with tempfile.TemporaryDirectory(prefix="intern-frames-") as tmp:
            frames = []
            for vi, v in enumerate(videos):
                for fi, im in enumerate(load_video(v, num_frames=self.num_frames, max_pixels=self.frame_max_pixels).frames):
                    p = Path(tmp) / f"v{vi}-f{fi:02d}.png"
                    im.save(p)
                    frames.append(str(p))
            frames = frames or images
            if len(frames) > 8:
                raise Unsupported("Intern-Decision release takes at most 8 images")
            qids = list(request["questions"])
            answers = {}
            for start in range(0, len(qids), MAX_QUESTIONS):
                sub = {q: copy.deepcopy(request["questions"][q]) for q in qids[start:start + MAX_QUESTIONS]}
                sub_request = {"state": text, "questions": sub}
                if frames:
                    sub_request["images"] = frames
                try:
                    raw = self.engine.predict(sub_request)
                    out = self.module.scale_result(raw, self.module.DEFAULT_TEMPERATURE)
                except ValueError as exc:
                    from jevalkit.schema import is_capacity_error

                    if is_capacity_error(str(exc)):
                        raise Unsupported(str(exc)) from exc
                    raise
                answers.update(out["answers"])
            return {"answers": answers}
