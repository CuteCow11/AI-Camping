from __future__ import annotations

import asyncio
import json
import logging
import time
from pathlib import Path
from typing import Any

import click

from gaugebench.analysis.score import score_prediction
from gaugebench.eval.cache import DiskCache, compute_cache_key
from gaugebench.eval.models import ModelSpec, call_model_async
from gaugebench.eval.prompts import build_prompt_and_images

LOGGER = logging.getLogger("gaugebench.eval")


def _score_bracket_probe(item: dict[str, Any], raw_answer: Any) -> dict[str, Any]:
    if item.get("factors", {}).get("occluded_tip"):
        from gaugebench.analysis.score import normalize_abstention

        ok = normalize_abstention(raw_answer)
        return {
            "correct": ok,
            "parsed_answer": "cannot_determine" if ok else raw_answer,
            "abs_error": None,
        }
    boxes = [
        lb["value"]
        for lb in item.get("label_boxes", [])
        if lb.get("ring", "outer") in ("outer", "log")
    ]
    vals = sorted(set(float(v) for v in boxes))
    needle = float(item["params"]["needle_value"])
    lo, hi = vals[0], vals[-1]
    for a, b in zip(vals, vals[1:], strict=True):
        if a <= needle <= b:
            lo, hi = a, b
            break
    if isinstance(raw_answer, str):
        import re

        # Match "lo-hi" before falling back to findall so "-" separator is not read as unary minus.
        sep_match = re.match(
            r"^\s*(-?(?:\d+(?:\.\d+)?|\.\d+))\s*(?:-|to|and|,)\s*(-?(?:\d+(?:\.\d+)?|\.\d+))\s*$",
            raw_answer.strip(),
            re.IGNORECASE,
        )
        if sep_match:
            nums = [float(sep_match.group(1)), float(sep_match.group(2))]
        else:
            nums = [float(x) for x in re.findall(r"-?(?:\d+(?:\.\d+)?|\.\d+)", raw_answer)]
        if len(nums) >= 2:
            p_lo, p_hi = sorted(nums[:2])
            ok = abs(p_lo - lo) < 1e-3 and abs(p_hi - hi) < 1e-3
            return {"correct": ok, "parsed_answer": f"{p_lo:g}-{p_hi:g}", "abs_error": None}
    return {"correct": False, "parsed_answer": raw_answer, "abs_error": None}


def _expand_conditions(condition: str, item: dict[str, Any]) -> list[str]:
    if condition == "all":
        conds = ["standard", "text_only"]
        if item["task_type"] in ("T1", "T2", "T3", "T6"):
            conds.append("zoom")
        if item["task_type"] in ("T1", "T2"):
            conds.extend(["probe_minor_tick", "probe_bracket"])
        return conds
    if condition == "zoom":
        return ["zoom"] if item["task_type"] in ("T1", "T2", "T3", "T6") else []
    if condition == "probe":
        if item["task_type"] in ("T1", "T2"):
            return ["probe_minor_tick", "probe_bracket"]
        return []
    return [condition]


async def _eval_single(
    sem: asyncio.Semaphore,
    item: dict[str, Any],
    spec: ModelSpec,
    cond: str,
    defaults: dict[str, Any],
    samples_dir: Path,
    cache: DiskCache,
    replay: bool,
) -> dict[str, Any]:
    prompt_text, img_paths = build_prompt_and_images(item, cond, samples_dir)
    key = compute_cache_key(spec.litellm_id, img_paths, prompt_text)
    cached = cache.get(key)

    if cached is not None:
        resp_data = cached
    elif replay:
        raise click.ClickException(
            f"cache miss in --replay mode for item={item['id']} "
            f"model={spec.name} cond={cond} key={key[:12]}"
        )
    elif spec.provider == "local_cv":
        from gaugebench.solver.hybrid_cv import solve_item_from_pixels

        t0 = time.perf_counter()
        if cond == "text_only" or not img_paths:
            parsed_cv = {
                "answer": "cannot_determine",
                "confidence": 0.0,
                "brief_reasoning": "pixel-only CV+OCR solver requires an image",
            }
        else:
            res_cv = await asyncio.to_thread(
                solve_item_from_pixels, img_paths, item["question"], item["task_type"]
            )
            parsed_cv = {
                "answer": res_cv["answer"],
                "confidence": res_cv.get("confidence", 0.85),
                "brief_reasoning": "pixel-only geometric rectification and annulus OCR",
            }
        resp_data = {
            "model_name": spec.name,
            "litellm_id": spec.litellm_id,
            "raw_text": json.dumps(parsed_cv),
            "parsed": parsed_cv,
            "latency_s": round(time.perf_counter() - t0, 4),
            "cost_usd": 0.0,
            "error": None,
        }
        cache.put(key, resp_data)
    else:
        hard_timeout = (
            int(defaults.get("timeout_seconds", 60)) * int(defaults.get("max_retries", 3)) + 30
        )
        async with sem:
            try:
                resp = await asyncio.wait_for(
                    call_model_async(
                        spec,
                        prompt_text,
                        img_paths,
                        temperature=float(defaults.get("temperature", 0.0)),
                        max_tokens=int(defaults.get("max_tokens", 300)),
                        max_retries=int(defaults.get("max_retries", 3)),
                        timeout_seconds=int(defaults.get("timeout_seconds", 60)),
                    ),
                    timeout=hard_timeout,
                )
            except TimeoutError:
                from gaugebench.eval.models import ModelResponse

                resp = ModelResponse(
                    model_name=spec.name,
                    litellm_id=spec.litellm_id,
                    raw_text="",
                    parsed=None,
                    latency_s=float(hard_timeout),
                    cost_usd=0.0,
                    error="TimeoutError: hard async call timeout exceeded",
                )
        resp_data = {
            "model_name": spec.name,
            "litellm_id": spec.litellm_id,
            "raw_text": resp.raw_text,
            "parsed": resp.parsed,
            "latency_s": resp.latency_s,
            "cost_usd": resp.cost_usd,
            "error": resp.error,
        }
        # Cache any non-error API response so deterministic JSON-parse failures replay cleanly.
        if resp.error is None:
            cache.put(key, resp_data)

    parsed = resp_data.get("parsed") or {}
    raw_ans = parsed.get("answer")
    confidence = parsed.get("confidence")
    reasoning = parsed.get("brief_reasoning", "")

    if cond in ("standard", "text_only", "zoom"):
        scored = score_prediction(item, raw_ans)
    elif cond == "probe_minor_tick":
        m_tick = float(item.get("factors", {}).get("minor_tick") or 0.0)
        probe_item = {
            "answer_type": "numeric",
            "answer": m_tick,
            "tolerance": max(1e-4, 0.05 * m_tick),
        }
        scored = (
            score_prediction(probe_item, raw_ans)
            if m_tick > 0
            else {"correct": None, "parsed_answer": raw_ans, "abs_error": None}
        )
    elif cond == "probe_bracket":
        scored = _score_bracket_probe(item, raw_ans)
    else:
        scored = {"correct": None, "parsed_answer": raw_ans, "abs_error": None}

    return {
        "id": item["id"],
        "task_type": item["task_type"],
        "difficulty": item["difficulty"],
        "model": spec.name,
        "litellm_id": spec.litellm_id,
        "condition": cond,
        "cache_key": key,
        "reference": item["answer"],
        "raw_answer": raw_ans,
        "parsed_answer": scored["parsed_answer"],
        "correct": scored["correct"],
        "abs_error": scored["abs_error"],
        "confidence": confidence,
        "brief_reasoning": reasoning,
        "latency_s": resp_data.get("latency_s", 0.0),
        "cost_usd": resp_data.get("cost_usd", 0.0),
        "error": resp_data.get("error"),
    }


def _select_stratified_items(
    items: list[dict[str, Any]], limit: int | None
) -> list[dict[str, Any]]:
    """Select a task-balanced subset while preserving counterfactual pairs and controls."""
    if limit is None or limit >= len(items):
        return items

    by_task: dict[str, list[dict[str, Any]]] = {}
    for it in items:
        by_task.setdefault(it["task_type"], []).append(it)

    per_t = max(1, limit // max(1, len(by_task)))
    selected: list[dict[str, Any]] = []
    seen: set[str] = set()
    by_pair: dict[str, list[dict[str, Any]]] = {}
    for it in items:
        if it.get("pair_id"):
            by_pair.setdefault(it["pair_id"], []).append(it)

    for tk in sorted(by_task):
        grp = by_task[tk]
        unans = [x for x in grp if x.get("factors", {}).get("occluded_tip")]
        paired = [x for x in grp if x.get("pair_id") is not None]
        regular = [
            x
            for x in grp
            if not x.get("factors", {}).get("occluded_tip") and x.get("pair_id") is None
        ]
        # Keep controls proportional (2 unans, up to 6 paired items) plus regular items.
        picked: list[dict[str, Any]] = []
        picked.extend(unans[: min(2, per_t)])
        for p_item in paired[: min(6, max(0, per_t - len(picked)))]:
            for partner in by_pair.get(p_item["pair_id"], [p_item]):
                if partner not in picked and len(picked) < per_t:
                    picked.append(partner)
        need = per_t - len(picked)
        if need > 0 and regular:
            step = max(1, len(regular) // need)
            picked.extend(regular[::step][:need])
        for x in picked:
            if x["id"] not in seen:
                selected.append(x)
                seen.add(x["id"])

    if len(selected) < limit:
        for it in items:
            if it["id"] not in seen:
                selected.append(it)
                seen.add(it["id"])
                if len(selected) >= limit:
                    break
    return selected[:limit]


def run_evaluation(
    tasks_path: Path,
    specs: list[ModelSpec],
    defaults: dict[str, Any],
    condition: str,
    limit: int | None,
    replay: bool,
    cache_dir: Path,
    out_path: Path,
) -> Path:
    """Evaluate selected models across items and conditions using async concurrency."""
    samples_dir = tasks_path.parent
    items = [
        json.loads(line)
        for line in tasks_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]

    cache = DiskCache(cache_dir)
    jobs: list[tuple[dict[str, Any], ModelSpec, str]] = []
    for spec in specs:
        effective_limit = limit if limit is not None else spec.eval_limit
        spec_items = _select_stratified_items(items, effective_limit)
        if spec.task_caps and limit is None:
            seen_counts: dict[str, int] = {}
            capped: list[dict[str, Any]] = []
            for it in spec_items:
                tk = it["task_type"]
                cap = spec.task_caps.get(tk)
                cnt = seen_counts.get(tk, 0)
                if cap is None or cnt < cap:
                    capped.append(it)
                    seen_counts[tk] = cnt + 1
            spec_items = capped
        for item in spec_items:
            for cond in _expand_conditions(condition, item):
                if spec.eval_conditions is not None and cond not in spec.eval_conditions:
                    continue
                jobs.append((item, spec, cond))

    async def _run_all() -> list[dict[str, Any]]:
        sem = asyncio.Semaphore(int(defaults.get("concurrency", 6)))
        results: list[dict[str, Any]] = []
        chunk_size = 24
        with click.progressbar(length=len(jobs), label="Evaluating models") as bar:
            for i in range(0, len(jobs), chunk_size):
                batch = jobs[i : i + chunk_size]
                coros = [
                    _eval_single(sem, item, spec, cond, defaults, samples_dir, cache, replay)
                    for item, spec, cond in batch
                ]
                for res in await asyncio.gather(*coros):
                    results.append(res)
                    bar.update(1)
        return results

    records = asyncio.run(_run_all())
    records.sort(key=lambda r: (r["model"], r["condition"], r["id"]))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec) + "\n")
    return out_path
