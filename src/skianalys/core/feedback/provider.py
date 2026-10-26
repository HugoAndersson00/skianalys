"""OpenAI adapter: one structured request with labelled images; no video uploads or tools."""

from __future__ import annotations

import base64

import av
import numpy as np


def jpeg_data_url(image: np.ndarray, max_side: int) -> str:
    """Encode without Qt, temporary image files, EXIF, filenames or source audio."""
    height, width = image.shape[:2]
    scale = min(1, max_side / max(width, height))
    out_w, out_h = max(2, int(width * scale) // 2 * 2), max(2, int(height * scale) // 2 * 2)
    frame = av.VideoFrame.from_ndarray(np.ascontiguousarray(image), format="rgb24")
    frame = frame.reformat(width=out_w, height=out_h, format="yuvj420p")
    codec = av.CodecContext.create("mjpeg", "w")
    codec.width, codec.height, codec.pix_fmt = out_w, out_h, "yuvj420p"
    packets = [*codec.encode(frame), *codec.encode(None)]
    encoded = b"".join(bytes(packet) for packet in packets)
    return "data:image/jpeg;base64," + base64.b64encode(encoded).decode("ascii")


def crop_skier(image: np.ndarray, box: np.ndarray) -> np.ndarray:
    """Generous body-height padding includes skis and poles when the source permits."""
    if not np.isfinite(box).all() or box[3] - box[1] < 20:
        return image
    height, width = image.shape[:2]
    body_height = float(box[3] - box[1])
    center = float((box[0] + box[2]) / 2)
    x0, x1 = max(0, int(center - 1.3 * body_height)), min(width, int(center + 1.3 * body_height))
    y0, y1 = max(0, int(box[1] - 0.25 * body_height)), min(height, int(box[3] + 0.35 * body_height))
    return image[y0:y1, x0:x1] if x1 > x0 and y1 > y0 else image


class AnalysisResponseError(ValueError):
    """Safe, actionable explanation without provider payloads."""


class OpenAIProvider:
    def __init__(self, api_key: str, model: str):
        self.api_key, self.model = api_key, model

    async def complete(self, instructions, content, schema, max_tokens):
        """One structured request: (parsed schema instance, model, (input, output) tokens)."""
        return await self._request(instructions, content, schema, max_tokens)

    async def _request(self, instructions, content, schema, max_tokens):
        from openai import AsyncOpenAI
        from openai.lib._pydantic import to_strict_json_schema

        options = {}
        if self.model.startswith(("gpt-5", "gpt-6")):
            options["reasoning"] = {"effort": "medium"}
        async with AsyncOpenAI(
            api_key=self.api_key,
            max_retries=0,
            timeout=180.0,
        ) as client:
            response = await client.responses.create(
                model=self.model,
                instructions=instructions,
                input=[{"role": "user", "content": content}],
                text={
                    "format": {
                        "type": "json_schema",
                        "name": schema.__name__,
                        "schema": to_strict_json_schema(schema),
                        "strict": True,
                    }
                },
                max_output_tokens=max_tokens,
                store=False,
                **options,
            )
        if response.status != "completed" or not response.output_text:
            raise AnalysisResponseError(
                "The AI response was incomplete or declined. The measured report is kept; "
                "retry explicitly or analyse a shorter range."
            )
        usage = response.usage
        return (
            schema.model_validate_json(response.output_text),
            response.model,
            (
                usage.input_tokens if usage else 0,
                usage.output_tokens if usage else 0,
            ),
        )


def friendly_error(exc: Exception) -> str:
    """Never echo provider payloads, credentials or exception reprs into logs/UI."""
    if isinstance(exc, AnalysisResponseError):
        return str(exc)
    status = getattr(exc, "status_code", None)
    if status in (401, 403):
        return "OpenAI rejected the key or model access. Check AI settings and account permissions."
    if status == 429:
        return "OpenAI rate or credit limit reached. Check your account and retry explicitly."
    if status == 404:
        return "This model is unavailable. Choose an accessible vision model in AI settings."
    if status and status >= 500:
        return "OpenAI is temporarily unavailable. The measured report is kept; retry explicitly."
    if isinstance(exc, ValueError):
        return (
            "The analysis response could not be validated. Try a shorter range or retry explicitly."
        )
    if isinstance(exc, ImportError):
        return "AI dependencies are missing. Install the current Skianalys package and restart."
    if isinstance(exc, OSError):
        return (
            "Could not read the video or connect to OpenAI. Check the file and internet connection."
        )
    return (
        "AI analysis failed. Check your internet connection, key and model, then retry explicitly."
    )
