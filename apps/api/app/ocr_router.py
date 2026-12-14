from __future__ import annotations

import base64
import json
import os
from typing import Any, Optional

import httpx


async def _call_gemini_free_ocr(image_bytes: bytes, prompt: str, api_key: str) -> Optional[dict[str, Any]]:
    url = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent?key={api_key}"
    b64_img = base64.b64encode(image_bytes).decode("ascii")
    payload = {
        "contents": [
            {
                "parts": [
                    {"text": prompt},
                    {"inline_data": {"mime_type": "image/png", "data": b64_img}},
                ]
            }
        ],
        "generationConfig": {"response_mime_type": "application/json", "temperature": 0.0},
    }
    try:
        async with httpx.AsyncClient(timeout=8.0) as client:
            resp = await client.post(url, json=payload)
            if resp.status_code != 200:
                return None
            data = resp.json()
            text = data["candidates"][0]["content"]["parts"][0]["text"]
            return json.loads(text)
    except Exception:
        return None


async def _call_groq_free_ocr(image_bytes: bytes, prompt: str, api_key: str) -> Optional[dict[str, Any]]:
    url = "https://api.groq.com/openai/v1/chat/completions"
    b64_img = base64.b64encode(image_bytes).decode("ascii")
    headers = {"Authorization": f"Bearer {api_key}", "Content-Type": "application/json"}
    payload = {
        "model": "llama-3.2-11b-vision-preview",
        "temperature": 0.0,
        "response_format": {"type": "json_object"},
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b64_img}"}},
                ],
            }
        ],
    }
    try:
        async with httpx.AsyncClient(timeout=8.0) as client:
            resp = await client.post(url, headers=headers, json=payload)
            if resp.status_code != 200:
                return None
            data = resp.json()
            text = data["choices"][0]["message"]["content"]
            return json.loads(text)
    except Exception:
        return None


async def route_cropped_ocr(ocr_crops: list[dict[str, Any]]) -> dict[str, Any]:
    """
    Stage 9 Hybrid Free-Tier OCR Router.
    Only sends cropped handwriting/score boxes (never full bubble sheets) to:
      1. Gemini 2.5 Flash Free Tier (GEMINI_API_KEY)
      2. Groq Cloud Vision Free Tier (GROQ_API_KEY)
      3. Local review flag fallback when no free keys are configured or quotas are hit.
    """
    gemini_key = os.getenv("GEMINI_API_KEY", "").strip()
    groq_key = os.getenv("GROQ_API_KEY", "").strip()
    results: dict[str, Any] = {"score_boxes": {}, "student_name": None, "provider": "none"}

    for crop in ocr_crops:
        kind = crop.get("kind")
        img_bytes = crop.get("image_bytes", b"")
        if not img_bytes:
            continue

        if kind == "score_box":
            q_num = crop["question_number"]
            max_d = crop.get("max_digits", 2)
            prompt = (
                f"Read the handwritten numeric score (up to {max_d} digits, e.g. '14' or '4.5') inside this box. "
                'Return strict JSON: {"value": "<string or empty>", "confidence": <0.0-1.0>}.'
            )
            parsed = None
            if gemini_key:
                parsed = await _call_gemini_free_ocr(img_bytes, prompt, gemini_key)
                if parsed is not None:
                    results["provider"] = "gemini-2.5-flash"
            if parsed is None and groq_key:
                parsed = await _call_groq_free_ocr(img_bytes, prompt, groq_key)
                if parsed is not None:
                    results["provider"] = "groq-vision"

            if parsed is not None:
                results["score_boxes"][q_num] = parsed
            else:
                results["score_boxes"][q_num] = {"value": "", "confidence": 0.0}

        elif kind == "student_name":
            prompt = (
                "Read the handwritten or printed student name inside this header box. "
                'Return strict JSON: {"student_name": "<string or empty>", "confidence": <0.0-1.0>}.'
            )
            parsed = None
            if gemini_key:
                parsed = await _call_gemini_free_ocr(img_bytes, prompt, gemini_key)
                if parsed is not None:
                    results["provider"] = "gemini-2.5-flash"
            if parsed is None and groq_key:
                parsed = await _call_groq_free_ocr(img_bytes, prompt, groq_key)
                if parsed is not None:
                    results["provider"] = "groq-vision"
            if parsed is not None:
                results["student_name"] = parsed

    return results
