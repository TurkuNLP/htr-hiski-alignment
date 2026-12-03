from dataclasses import dataclass, field
from functools import lru_cache
import json as stdlib_json
import logging
import re

import orjson as json
from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams

from src.toponym_column_detection_utils import (
    column_mean_value_len,
    should_score_cell,
)

logger = logging.getLogger(__name__)

COLUMN_TYPES = ("toponyms", "names", "dates", "numbers", "other")


@dataclass
class ToponymColumnDetectionConfig:
    # Heuristics to filter candidate columns before calling the LLM
    isdigit_threshold: float = 0.5
    min_cell_len: int = 2
    min_scorable_fraction: float = 0.25
    max_mean_n_words: float = 2.0
    min_mean_alphabetic_value_len: float = 3.0

    # Model configuration
    model: str = "Qwen/Qwen3.8-27B"
    dtype: str = "auto"
    max_model_len: int = 4096
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    enable_thinking: bool = False
    temperature: float = 0.0
    max_new_tokens: int = 512
    tokens_per_column: int = 48
    max_columns_per_call: int = 12
    use_structured_outputs: bool = True
    raise_on_error: bool = False
    max_num_seqs: int = 256
    gdn_prefill_backend: str = "triton"

    # Prompt configuration
    n_cells: int = 20
    skip_empty: bool = True
    max_cell_chars: int = 40
    task_hint: str = ""
    system_prompt: str = (
        "Classify all candidate OCR-read table columns from a single page of "
        "historical Finnish/Swedish church migration records (people moving "
        "in/out of a parish). The input is a JSON object mapping each column "
        'ID (e.g. "col_2", "col_5") to its list of cell texts in left-to-right '
        "table order (some blank or mostly-numeric columns may have been "
        "filtered out beforehand). Cells may mix Finnish and Swedish and "
        "contain OCR typos, merged/split words, headers, ditto marks, or "
        "occasional stray values.\n"
        "Use the other columns on the page as context to understand the table "
        "structure, but judge every column independently: a page may contain "
        "zero, one, or multiple toponym columns (e.g., origin parish, "
        "destination parish, village/farm).\n"
        "Task: for each column ID in the input, decide its column_type and "
        "whether its primary purpose is place names (toponyms: parishes, "
        "villages, farms, towns, including inflected/abbreviated forms like "
        "'Turusta', 'fr. Åbo', 'H:fors').\n"
        "- is_toponym is true if the majority of meaningful cells in that "
        "column are toponyms, even with heavy OCR misspellings or a few stray "
        "non-place values.\n"
        "- is_toponym is false if that column mainly contains personal names "
        "(usually first + last name), occupations, dates/months/years, "
        "numbers, or remarks. Do not mistake Finnish/Swedish month names for "
        "places.\n"
    )
    answer_format: str = (
        "Answer with a compact JSON object only (no extra text or markdown). "
        "Use the exact same column ID keys as the input. Each value must be "
        'an object with keys "column_type" and "is_toponym": '
        '{"col_2":{"column_type":"toponyms"|"names"|"dates"|"numbers"|"other",'
        '"is_toponym": true|false},...}'
    )

    column_item_schema: dict = field(
        default_factory=lambda: {
            "type": "object",
            "properties": {
                "column_type": {
                    "type": "string",
                    "enum": list(COLUMN_TYPES),
                },
                "is_toponym": {"type": "boolean"},
            },
            "required": ["column_type", "is_toponym"],
            "additionalProperties": False,
        }
    )

    def system_message(self) -> str:
        parts = [self.system_prompt, self.task_hint, self.answer_format]
        return " ".join(part.strip() for part in parts if part.strip())


def is_candidate_column(
    column: list[str], config: ToponymColumnDetectionConfig
) -> bool:
    """Heuristic check that a column can be a toponym column."""
    non_empty = list(filter(bool, column))
    if not non_empty:
        return False

    n_scorable = sum(
        should_score_cell(c, config.isdigit_threshold, config.min_cell_len)
        for c in non_empty
    )
    if n_scorable / len(non_empty) < config.min_scorable_fraction:
        return False

    mean_n_words = sum(len(c.split()) for c in column) / len(column)
    if mean_n_words > config.max_mean_n_words:
        return False

    alphabetic = ["".join(filter(str.isalpha, c)) for c in column]
    if column_mean_value_len(alphabetic) < config.min_mean_alphabetic_value_len:
        return False

    return True


def prepare_column(
    column: list[str], config: ToponymColumnDetectionConfig
) -> list[str]:
    cells = [c.replace("\n", " ").strip() for c in column]
    if config.skip_empty:
        cells = [c for c in cells if c]
    cells = cells[: config.n_cells]
    return [c[: config.max_cell_chars] if c else "(empty)" for c in cells]


def render_page(
    page_columns: list[tuple[str, list[str]]],
    config: ToponymColumnDetectionConfig,
) -> str:
    """Render candidate (col_id, column) pairs as a pretty JSON object string."""
    lines = [
        f"  {json.dumps(col_id).decode('utf-8')}: "
        f"{json.dumps(prepare_column(col, config)).decode('utf-8')}"
        for col_id, col in page_columns
    ]
    return "{\n" + ",\n".join(lines) + "\n}"


@lru_cache(maxsize=2048)
def _cached_default_page_schema(col_ids: tuple[str, ...]) -> dict:
    item_schema = {
        "type": "object",
        "properties": {
            "column_type": {"type": "string", "enum": list(COLUMN_TYPES)},
            "is_toponym": {"type": "boolean"},
        },
        "required": ["column_type", "is_toponym"],
        "additionalProperties": False,
    }
    return {
        "type": "object",
        "properties": {cid: item_schema for cid in col_ids},
        "required": list(col_ids),
        "additionalProperties": False,
    }


def build_page_answer_schema(
    col_ids: tuple[str, ...], config: ToponymColumnDetectionConfig
) -> dict:
    default_item = {
        "type": "object",
        "properties": {
            "column_type": {"type": "string", "enum": list(COLUMN_TYPES)},
            "is_toponym": {"type": "boolean"},
        },
        "required": ["column_type", "is_toponym"],
        "additionalProperties": False,
    }
    if config.column_item_schema == default_item:
        return _cached_default_page_schema(col_ids)
    return {
        "type": "object",
        "properties": {cid: config.column_item_schema for cid in col_ids},
        "required": list(col_ids),
        "additionalProperties": False,
    }


def create_client(config: ToponymColumnDetectionConfig) -> LLM:
    return LLM(
        model=config.model,
        dtype=config.dtype,
        max_model_len=config.max_model_len,
        gpu_memory_utilization=config.gpu_memory_utilization,
        tensor_parallel_size=config.tensor_parallel_size,
        max_num_seqs=config.max_num_seqs,
        gdn_prefill_backend=config.gdn_prefill_backend,
        enable_prefix_caching=False,
        language_model_only=True,
    )


def _extract_json_objects(text: str) -> list[dict]:
    """Extract valid JSON objects embedded in text via JSONDecoder.raw_decode."""
    decoder = stdlib_json.JSONDecoder()
    values: list[dict] = []
    idx = 0
    n = len(text)
    while idx < n:
        if text[idx] == "{":
            try:
                val, end = decoder.raw_decode(text, idx)
                if isinstance(val, dict):
                    values.append(val)
                idx = end
                continue
            except stdlib_json.JSONDecodeError:
                pass
        idx += 1
    return values


def _coerce_bool(val: object) -> bool | None:
    if isinstance(val, bool):
        return val
    if isinstance(val, str) and val.strip().lower() in ("true", "false"):
        return val.strip().lower() == "true"
    return None


def _unwrap_mapping(obj: dict, expected_set: set[str]) -> dict:
    """Unwrap e.g. {'columns': {'col_2': ...}} if wrapped in a single outer key."""
    if any(k in expected_set for k in obj):
        return obj
    if len(obj) == 1:
        inner = next(iter(obj.values()))
        if isinstance(inner, dict) and any(k in expected_set for k in inner):
            return inner
    return obj


def parse_page_answer(
    text: str, expected_ids: list[str]
) -> tuple[bool, dict[str, dict], str]:
    """
    Parse a JSON object mapping col_id -> {column_type, is_toponym}.
    Supports partial recovery so valid columns on a page are preserved even if
    another column entry is missing or malformed.
    """
    cleaned = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    cleaned = re.sub(r"^```(?:json)?\s*|\s*```$", "", cleaned, flags=re.S).strip()

    candidates: list[dict] = []
    try:
        top = json.loads(cleaned)
        if isinstance(top, dict):
            candidates.append(top)
    except Exception:
        candidates.extend(reversed(_extract_json_objects(cleaned)))

    if not candidates:
        return False, {}, "no_json_object_found"

    expected_set = set(expected_ids)
    best_parsed: dict[str, dict] = {}
    best_err = "no_matching_keys"

    for raw_obj in candidates:
        mapping = _unwrap_mapping(raw_obj, expected_set)
        parsed: dict[str, dict] = {}
        missing: list[str] = []
        invalid: list[str] = []

        for cid in expected_ids:
            if cid not in mapping:
                missing.append(cid)
                continue
            entry = mapping[cid]
            if not isinstance(entry, dict):
                invalid.append(f"{cid}:not_object")
                continue
            b = _coerce_bool(entry.get("is_toponym"))
            if b is None:
                invalid.append(f"{cid}:invalid_is_toponym")
                continue
            col_type = entry.get("column_type", "")
            parsed[cid] = {
                "column_type": "" if col_type is None else str(col_type),
                "is_toponym": b,
            }

        if not missing and not invalid:
            return True, parsed, ""

        if len(parsed) >= len(best_parsed):
            best_parsed = parsed
            err_parts = []
            if missing:
                err_parts.append(f"missing={missing}")
            if invalid:
                err_parts.append(f"invalid={invalid}")
            best_err = "; ".join(err_parts)

    return False, best_parsed, best_err


def classify_pages(
    client: LLM,
    config: ToponymColumnDetectionConfig,
    candidate_pages: list[list[tuple[int, list[str]]]],
) -> list[list[int]]:
    """
    Classify batches of candidate columns grouped per page.
    candidate_pages: for each non-empty page, [(col_idx, column_cells), ...].
    Returns detected col_idx list for each entry in candidate_pages.
    """
    # Split any unusually wide page into chunks of at most max_columns_per_call
    # so prompt + completion never exceeds max_model_len.
    requests: list[tuple[int, list[tuple[int, str, list[str]]]]] = []
    step = max(1, config.max_columns_per_call)
    for page_pos, cols in enumerate(candidate_pages):
        for offset in range(0, len(cols), step):
            chunk = [
                (col_idx, f"col_{col_idx}", col_cells)
                for col_idx, col_cells in cols[offset : offset + step]
            ]
            requests.append((page_pos, chunk))

    system_msg = config.system_message()
    conversations = []
    sampling_params_list = []

    for _, chunk in requests:
        col_ids = tuple(cid for _, cid, _ in chunk)
        user_content = render_page(
            [(cid, cells) for _, cid, cells in chunk], config
        )
        conversations.append(
            [
                {"role": "system", "content": system_msg},
                {"role": "user", "content": user_content},
            ]
        )
        max_tokens = max(
            config.max_new_tokens,
            config.tokens_per_column * len(col_ids),
        )
        structured = (
            StructuredOutputsParams(
                json=build_page_answer_schema(col_ids, config)
            )
            if config.use_structured_outputs
            else None
        )
        sampling_params_list.append(
            SamplingParams(
                temperature=config.temperature,
                max_tokens=max_tokens,
                structured_outputs=structured,
            )
        )

    outputs = client.chat(
        conversations,
        sampling_params_list,
        chat_template_kwargs={"enable_thinking": config.enable_thinking},
        use_tqdm=False,
    )

    detected_per_page: list[list[int]] = [[] for _ in candidate_pages]
    for (page_pos, chunk), output in zip(requests, outputs):
        expected_ids = [cid for _, cid, _ in chunk]
        raw_text = output.outputs[0].text
        all_ok, parsed, parse_err = parse_page_answer(raw_text, expected_ids)

        if not all_ok:
            error = ValueError(
                f"page classification incomplete ({parse_err}): {raw_text!r}"
            )
            if config.raise_on_error:
                raise error
            logger.warning(
                "page classification issue (%d/%d cols parsed, missing treated as non-toponym): %s",
                len(parsed),
                len(expected_ids),
                error,
            )

        for col_idx, cid, _ in chunk:
            item = parsed.get(cid)
            if item is not None:
                logger.debug(
                    "llm %s column_type: %s, is_toponym: %s",
                    cid,
                    item["column_type"],
                    item["is_toponym"],
                )
                if item["is_toponym"]:
                    detected_per_page[page_pos].append(col_idx)

    return [sorted(cols) for cols in detected_per_page]


def find_toponym_columns_batch(
    pages: list[list[list[str]]],
    config: ToponymColumnDetectionConfig | None = None,
    client: LLM | None = None,
) -> list[list[int]]:
    """
    Toponym column indices for each page, classifying all candidate columns on
    a page together in a single LLM prompt.

    Drop-in replacement for src.toponym_column_detection_llm.find_toponym_columns_batch.
    """
    config = config or ToponymColumnDetectionConfig()
    normalized_pages = [
        [
            ["" if cell is None else str(cell) for cell in col]
            for col in columns
        ]
        for columns in pages
    ]

    active_page_indices: list[int] = []
    candidate_pages: list[list[tuple[int, list[str]]]] = []

    for page_i, columns in enumerate(normalized_pages):
        page_cands = [
            (col_i, col)
            for col_i, col in enumerate(columns)
            if is_candidate_column(col, config)
        ]
        if page_cands:
            active_page_indices.append(page_i)
            candidate_pages.append(page_cands)

    result: list[list[int]] = [[] for _ in normalized_pages]
    if not candidate_pages:
        return result

    if client is None:
        client = create_client(config)

    detected_active = classify_pages(client, config, candidate_pages)
    for page_i, detected_cols in zip(active_page_indices, detected_active):
        result[page_i] = detected_cols

    return result
