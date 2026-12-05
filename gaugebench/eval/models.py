from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import litellm
import yaml
from dotenv import load_dotenv

litellm.suppress_debug_info = True
litellm.drop_params = True
logging.getLogger("LiteLLM").setLevel(logging.WARNING)


@dataclass(frozen=True)
class ModelSpec:
    name: str
    litellm_id: str
    provider: str
    env_key: str


@dataclass(frozen=True)
class ModelResponse:
    model_name: str
    litellm_id: str
    raw_text: str
    parsed: dict[str, Any] | None
    latency_s: float
    cost_usd: float
    error: str | None = None


def load_model_specs(config_path: Path) -> tuple[dict[str, Any], list[ModelSpec]]:
    load_dotenv()
    raw = yaml.safe_load(config_path.read_text(encoding="utf-8"))
    defaults = raw.get("defaults", {})
    specs = [
        ModelSpec(
            name=entry["name"],
            litellm_id=entry["litellm_id"],
            provider=entry["provider"],
            env_key=entry["env_key"],
        )
        for entry in raw["models"]
    ]
    return defaults, specs


def encode_image_data_url(image_path: Path) -> str:
    payload = base64.b64encode(image_path.read_bytes()).decode("ascii")
    return f"data:image/png;base64,{payload}"


def build_messages(prompt_text: str, image_paths: list[Path]) -> list[dict[str, Any]]:
    content: list[dict[str, Any]] = [{"type": "text", "text": prompt_text}]
    for img_path in image_paths:
        content.append(
            {
                "type": "image_url",
                "image_url": {"url": encode_image_data_url(img_path)},
            }
        )
    return [{"role": "user", "content": content}]


def _extract_json(raw_text: str) -> dict[str, Any] | None:
    stripped = raw_text.strip()
    if stripped.startswith("```"):
        lines = stripped.splitlines()
        if len(lines) >= 3:
            stripped = "\n".join(lines[1:-1]).strip()
    try:
        obj = json.loads(stripped)
        return obj if isinstance(obj, dict) else None
    except json.JSONDecodeError:
        start = stripped.find("{")
        end = stripped.rfind("}")
        if start != -1 and end > start:
            try:
                obj = json.loads(stripped[start : end + 1])
                return obj if isinstance(obj, dict) else None
            except json.JSONDecodeError:
                return None
        return None


async def call_model_async(
    spec: ModelSpec,
    prompt_text: str,
    image_paths: list[Path],
    *,
    temperature: float = 0.0,
    max_tokens: int = 512,
    max_retries: int = 3,
    timeout_seconds: int = 60,
) -> ModelResponse:
    """Call a multimodal model via LiteLLM with exponential backoff and one JSON repair attempt."""
    if not os.environ.get(spec.env_key):
        return ModelResponse(
            model_name=spec.name,
            litellm_id=spec.litellm_id,
            raw_text="",
            parsed=None,
            latency_s=0.0,
            cost_usd=0.0,
            error=f"missing environment variable {spec.env_key}",
        )

    messages = build_messages(prompt_text, image_paths)
    last_error = ""
    raw_text = ""
    latency_s = 0.0
    cost_usd = 0.0

    for attempt in range(max_retries):
        t0 = time.perf_counter()
        try:
            resp = await litellm.acompletion(
                model=spec.litellm_id,
                messages=messages,
                temperature=temperature,
                max_tokens=max_tokens,
                timeout=timeout_seconds,
            )
            latency_s = time.perf_counter() - t0
            raw_text = (resp.choices[0].message.content or "").strip()
            try:
                cost_usd = float(litellm.completion_cost(completion_response=resp))
            except Exception:
                cost_usd = 0.0
            last_error = ""
            break
        except Exception as exc:
            latency_s = time.perf_counter() - t0
            last_error = f"{type(exc).__name__}: {exc}"
            if attempt < max_retries - 1:
                await asyncio.sleep(2**attempt)

    if last_error:
        return ModelResponse(
            model_name=spec.name,
            litellm_id=spec.litellm_id,
            raw_text=raw_text,
            parsed=None,
            latency_s=latency_s,
            cost_usd=cost_usd,
            error=last_error,
        )

    parsed = _extract_json(raw_text)
    if parsed is None:
        repair_messages = messages + [
            {"role": "assistant", "content": raw_text},
            {
                "role": "user",
                "content": (
                    "Your previous response was not valid JSON. "
                    'Reply with strictly valid JSON: {"answer": ..., '
                    '"confidence": ..., "brief_reasoning": ...}.'
                ),
            },
        ]
        t0 = time.perf_counter()
        try:
            repair_resp = await litellm.acompletion(
                model=spec.litellm_id,
                messages=repair_messages,
                temperature=0.0,
                max_tokens=max_tokens,
                timeout=timeout_seconds,
            )
            latency_s += time.perf_counter() - t0
            repaired_text = (repair_resp.choices[0].message.content or "").strip()
            parsed = _extract_json(repaired_text)
            if parsed is not None:
                raw_text = repaired_text
            try:
                cost_usd += float(litellm.completion_cost(completion_response=repair_resp))
            except Exception:
                pass
        except Exception as exc:
            last_error = f"json repair failed: {type(exc).__name__}: {exc}"

    return ModelResponse(
        model_name=spec.name,
        litellm_id=spec.litellm_id,
        raw_text=raw_text,
        parsed=parsed,
        latency_s=latency_s,
        cost_usd=cost_usd,
        error=last_error or None,
    )


async def smoke_test_models(
    specs: list[ModelSpec], defaults: dict[str, Any]
) -> list[ModelResponse]:
    prompt = (
        'Reply strictly with JSON: {"answer": "ok", "confidence": 1.0, '
        '"brief_reasoning": "connectivity check"}.'
    )
    tasks = [
        call_model_async(
            spec,
            prompt,
            [],
            temperature=float(defaults.get("temperature", 0.0)),
            max_tokens=256,
            max_retries=2,
            timeout_seconds=int(defaults.get("timeout_seconds", 60)),
        )
        for spec in specs
    ]
    return list(await asyncio.gather(*tasks))
