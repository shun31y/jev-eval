"""JevalKit adapter for DJev (DiffusionGemma-26B-A4B fine-tunes) behind a /v1/systemone server.

Serving path: vLLM v0.34.0 + ``examples/features/structured_diffusion/structured_server.py``
(vLLM PR #57250, the structured-read server the DJev cards point to; the card's own
Turbo-dLLM fork is not public). Operating point from the
snowicarus/diffusiongemma-26b-djev-v10-step160 card: ``think=0``, ``samples=4``, canvas 64.

Request: JevalKit's native shared-state request is forwarded whole (all questions of
a state in one call; the server chunks them over the canvas). Images go in the
``images`` array as data URLs. Videos have no native path on this server: they are
sent as ``num_frames`` uniformly sampled frames, as images in temporal order —
outside the card's evaluated setting (text-only fine-tune), recorded in metadata.
"""

from __future__ import annotations

import base64
import io

from jevalkit.models._http import HttpDecisionModel, media_data_url
from jevalkit.models.media import state_parts

from jev_eval.media import load_video


def _jpeg_data_url(im, quality=95):
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


class DJevSystemOne(HttpDecisionModel):
    modalities = frozenset({"text", "image", "video"})

    def __init__(self, endpoint, model, samples=4, think=0, num_frames=16, timeout=900, **options):
        options.pop("root", None)
        super().__init__(endpoint, model, timeout=timeout, media_format="top_level", **options)
        self.samples, self.think, self.num_frames = samples, int(think), int(num_frames)

    def predict(self, request, *, media_root=None, assets=None):
        import copy

        text, images, videos = state_parts(request["state"], media_root)
        encoded = [media_data_url(p, media_root) for p in images]
        for v in videos:
            encoded += [_jpeg_data_url(f) for f in load_video(v, num_frames=self.num_frames).frames]
        payload = {"model": self.model, "state": text, "questions": copy.deepcopy(request["questions"]),
                   "samples": self.samples, "think": self.think}
        if encoded:
            payload["images"] = encoded
        response = self.post(payload)
        # keep only JevalKit's answer shapes; diagnostics stay out of the scored response
        return {"answers": response["answers"]}

    def metadata(self):
        meta = super().metadata()
        meta.update(
            samples=self.samples,
            think=self.think,
            video=f"{self.num_frames} uniform frames sent as JPEG(q95) images in order (no native video path)",
            server="vLLM v0.34.0 examples/features/structured_diffusion/structured_server.py, canvas 64, constrained reads",
        )
        return meta
