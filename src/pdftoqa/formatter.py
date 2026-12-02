"""Dataset formatters (Alpaca & ChatML messages) and chunk-grouped train/eval splits."""

from __future__ import annotations

import json
import random
from collections import defaultdict
from collections.abc import Sequence
from pathlib import Path
from typing import Any

DEFAULT_SYSTEM_PROMPT = (
    "You are a helpful domain assistant. Answer accurately and concisely "
    "based on verified domain documentation."
)


def _extract_qa_pair(item: dict[str, Any]) -> tuple[str, str]:
    """Extract (question, answer) supporting question/answer, QUESTION/ANSWER, and Alpaca."""
    lowered = {str(k).lower(): v for k, v in item.items()}
    question = lowered.get("question") or lowered.get("instruction") or ""
    answer = lowered.get("answer") or lowered.get("output") or ""
    return str(question).strip(), str(answer).strip()


def format_qa_record(
    item: dict[str, Any],
    fmt: str = "alpaca",
    system_prompt: str | None = None,
    *,
    include_metadata: bool = False,
) -> dict[str, Any]:
    """Format a verified QA dict into clean Alpaca or ChatML messages JSONL schema."""
    question, answer = _extract_qa_pair(item)
    fmt_key = fmt.strip().lower()

    if fmt_key == "alpaca":
        record: dict[str, Any] = {
            "instruction": question,
            "input": "",
            "output": answer,
        }
    elif fmt_key in {"messages", "chatml"}:
        sys_text = (system_prompt or DEFAULT_SYSTEM_PROMPT).strip()
        record = {
            "messages": [
                {"role": "system", "content": sys_text},
                {"role": "user", "content": question},
                {"role": "assistant", "content": answer},
            ]
        }
    else:
        raise ValueError(
            f"Unsupported dataset format '{fmt}'. Choose 'alpaca' or 'messages'."
        )

    if include_metadata:
        meta: dict[str, Any] = {}
        for key in (
            "chunk_id",
            "matched_chunk_id",
            "source_file",
            "page_start",
            "page_end",
            "grounding_score",
        ):
            if key in item and item[key] is not None:
                meta[key] = item[key]
        if meta:
            record["metadata"] = meta

    return record


def split_train_eval(
    items: Sequence[dict[str, Any]],
    *,
    eval_ratio: float = 0.2,
    seed: int = 42,
    group_by_chunk: bool = True,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically split QA items into (train, eval), preventing chunk leakage."""
    if not (0.0 <= eval_ratio < 1.0):
        raise ValueError("eval_ratio must be in the range [0.0, 1.0).")

    item_list = list(items)
    if not item_list or eval_ratio == 0.0 or len(item_list) < 2:
        return item_list, []

    rng = random.Random(seed)
    target_eval = max(1, min(len(item_list) - 1, round(len(item_list) * eval_ratio)))

    if group_by_chunk:
        groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for idx, item in enumerate(item_list):
            cid = str(item.get("chunk_id") or item.get("matched_chunk_id") or "")
            key = cid if cid else f"__ungrouped_{idx}"
            groups[key].append(item)

        if len(groups) >= 2:
            keys = sorted(groups.keys())
            rng.shuffle(keys)

            eval_items: list[dict[str, Any]] = []
            train_items: list[dict[str, Any]] = []

            for key in keys:
                group = groups[key]
                remaining_after = len(item_list) - len(eval_items) - len(group)
                if len(eval_items) < target_eval and remaining_after >= 1:
                    eval_items.extend(group)
                else:
                    train_items.extend(group)

            if train_items and eval_items:
                return train_items, eval_items

    indices = list(range(len(item_list)))
    rng.shuffle(indices)
    eval_idx = set(indices[:target_eval])
    train_items = [item for idx, item in enumerate(item_list) if idx not in eval_idx]
    eval_items = [item for idx, item in enumerate(item_list) if idx in eval_idx]
    return train_items, eval_items


def write_jsonl(records: Sequence[dict[str, Any]], path: Path | str) -> Path:
    """Write a sequence of dicts as UTF-8 JSON Lines."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fh:
        for record in records:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
    return out_path


def read_jsonl(path: Path | str) -> list[dict[str, Any]]:
    """Read a UTF-8 JSON Lines file into a list of dictionaries."""
    in_path = Path(path)
    records: list[dict[str, Any]] = []
    with in_path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            parsed = json.loads(stripped)
            if not isinstance(parsed, dict):
                raise ValueError(
                    f"Expected JSON object on line {line_no} of {in_path}"
                )
            records.append(parsed)
    return records
