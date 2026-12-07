from dataclasses import dataclass, field
from functools import lru_cache
import logging

import orjson as json
from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams

logger = logging.getLogger(__name__)

COLUMN_TYPES = ("toponyms", "names", "dates", "numbers", "other")

DEFAULT_COLUMN_SCHEMA = {
    "type": "object",
    "properties": {
        "column_type": {"type": "string", "enum": list(COLUMN_TYPES)},
        "is_toponym": {"type": "boolean"},
    },
    "required": ["column_type", "is_toponym"],
    "additionalProperties": False,
}


@dataclass
class ToponymColumnDetectionConfig:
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
    max_columns_per_call: int = 16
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
        "Classify all OCR-read table columns from a single page of "
        "historical Finnish/Swedish church migration records (people moving "
        "in/out of a parish). The input is a JSON object mapping each column "
        'ID (e.g. "col_0", "col_1", ...) to its list of cell texts in '
        "left-to-right table order. Cells may mix Finnish and Swedish and "
        "contain OCR typos, merged/split words, headers, ditto marks, or "
        "occasional stray values.\n"
        "Use the other columns on the page as context to understand the "
        "table structure, but judge every column independently: a page may "
        "contain zero, one, or multiple toponym columns (e.g., origin "
        "parish, destination parish, village/farm).\n"
        "Task: for each column ID in the input, decide its column_type and "
        "whether its primary purpose is place names (toponyms: parishes, "
        "villages, farms, towns, including inflected/abbreviated forms like "
        "'Turusta', 'fr. Åbo', 'H:fors').\n"
        "- is_toponym is true if the majority of meaningful cells in that "
        "column are toponyms, even with heavy OCR misspellings or a few "
        "stray non-place values.\n"
        "- is_toponym is false if that column is empty or mainly contains "
        "personal names (usually first + last name), occupations, "
        "dates/months/years, numbers, or remarks. Do not mistake "
        "Finnish/Swedish month names for places.\n"
    )
    answer_format: str = (
        "Answer with a compact JSON object only (no extra text or markdown). "
        "Use the exact same column ID keys as the input. Each value must be an "
        'object with keys "column_type" and "is_toponym": '
        '{'
            '"col_2":{'
                '"column_type":"toponyms"|"names"|"dates"|"numbers"|"other",'
                '"is_toponym":true|false'
            '},'
            '...'
        '}'
    )
    column_schema: dict = field(
        default_factory=lambda: dict(DEFAULT_COLUMN_SCHEMA)
    )

    def system_message(self) -> str:
        parts = [self.system_prompt, self.task_hint, self.answer_format]
        return " ".join(part.strip() for part in parts if part.strip())


def prepare_column(
    column: list[str], config: ToponymColumnDetectionConfig
) -> list[str]:
    cells = [cell.replace("\n", " ").strip() for cell in column]
    if config.skip_empty:
        cells = [cell for cell in cells if cell]
    cells = cells[: config.n_cells]
    return [cell[: config.max_cell_chars] if cell else "(empty)" for cell in cells]


def render_page(
    named_columns: list[tuple[str, list[str]]],
    config: ToponymColumnDetectionConfig,
) -> str:
    """Format a page's columns as a JSON object mapping col_id -> cell list."""
    lines = []
    for column_id, column in named_columns:
        encoded_id = json.dumps(column_id).decode("utf-8")
        encoded_cells = json.dumps(prepare_column(column, config)).decode("utf-8")
        lines.append(f"  {encoded_id}: {encoded_cells}")
    return "{\n" + ",\n".join(lines) + "\n}"


@lru_cache(maxsize=2048)
def _default_page_schema(column_ids: tuple[str, ...]) -> dict:
    return {
        "type": "object",
        "properties": {
            column_id: DEFAULT_COLUMN_SCHEMA for column_id in column_ids
        },
        "required": list(column_ids),
        "additionalProperties": False,
    }


def build_page_schema(
    column_ids: tuple[str, ...], config: ToponymColumnDetectionConfig
) -> dict:
    if config.column_schema == DEFAULT_COLUMN_SCHEMA:
        return _default_page_schema(column_ids)
    return {
        "type": "object",
        "properties": {
            column_id: config.column_schema for column_id in column_ids
        },
        "required": list(column_ids),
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


def parse_page_output(
    text: str,
    expected_column_ids: tuple[str, ...],
    config: ToponymColumnDetectionConfig,
) -> dict[str, dict]:
    """
    Parse and validate the model's JSON output directly without reshaping it:
    {"col_0": {"column_type": ..., "is_toponym": bool}, ...}.
    """
    try:
        parsed = json.loads(text)
        if not isinstance(parsed, dict):
            raise TypeError(f"expected JSON object, got {type(parsed).__name__}")

        for column_id in expected_column_ids:
            entry = parsed[column_id]
            if not isinstance(entry, dict):
                raise TypeError(
                    f"{column_id}: expected object, got {type(entry).__name__}"
                )
            if not isinstance(entry["column_type"], str):
                raise TypeError(f"{column_id}: expected string column_type")
            if not isinstance(entry["is_toponym"], bool):
                raise TypeError(f"{column_id}: expected boolean is_toponym")

        return parsed
    except (json.JSONDecodeError, KeyError, TypeError) as err:
        error = ValueError(f"unparseable page answer: {text!r}")
        if config.raise_on_error:
            raise error from err
        logger.warning(
            "page classification failed, returning empty dict: %s",
            error,
        )
        return {}


def build_page_prompts(
    pages: list[list[list[str]]], config: ToponymColumnDetectionConfig
) -> list[tuple[int, list[tuple[str, list[str]]]]]:
    """
    Pair each non-empty page with its named columns, splitting unusually wide
    pages so each LLM call stays within max_columns_per_call.
    """
    prompts = []
    max_cols = max(1, config.max_columns_per_call)

    for page_index, columns in enumerate(pages):
        if not columns:
            continue
        named_columns = [
            (f"col_{col_index}", column)
            for col_index, column in enumerate(columns)
        ]
        for start in range(0, len(named_columns), max_cols):
            prompts.append((page_index, named_columns[start : start + max_cols]))

    return prompts


def classify_pages(
    client: LLM,
    config: ToponymColumnDetectionConfig,
    pages: list[list[list[str]]],
) -> list[dict[str, dict]]:
    """
    Classify all columns on each page and return the parsed model outputs:
    one {"col_0": {"column_type": ..., "is_toponym": ...}, ...} dict per page.
    """
    page_prompts = build_page_prompts(pages, config)
    results = [{} for _ in pages]
    if not page_prompts:
        return results

    system_message = config.system_message()
    conversations = []
    sampling_params_list = []

    for _, named_columns in page_prompts:
        column_ids = tuple(column_id for column_id, _ in named_columns)
        conversations.append(
            [
                {"role": "system", "content": system_message},
                {"role": "user", "content": render_page(named_columns, config)},
            ]
        )

        max_tokens = max(
            config.max_new_tokens,
            config.tokens_per_column * len(column_ids),
        )
        structured_outputs = (
            StructuredOutputsParams(json=build_page_schema(column_ids, config))
            if config.use_structured_outputs
            else None
        )
        sampling_params_list.append(
            SamplingParams(
                temperature=config.temperature,
                max_tokens=max_tokens,
                structured_outputs=structured_outputs,
            )
        )

    outputs = client.chat(
        conversations,
        sampling_params_list,
        chat_template_kwargs={"enable_thinking": config.enable_thinking},
        use_tqdm=False,
    )

    for (page_index, named_columns), output in zip(page_prompts, outputs):
        expected_ids = tuple(column_id for column_id, _ in named_columns)
        raw_text = output.outputs[0].text
        parsed = parse_page_output(raw_text, expected_ids, config)
        results[page_index].update(parsed)

    return results


def find_toponym_columns_batch(
    pages: list[list[list[str]]],
    config: ToponymColumnDetectionConfig | None = None,
    client: LLM | None = None,
) -> list[dict[str, dict]]:
    """
    Normalize page cells and return the parsed page-level LLM classifications
    for each page without modifying them.
    """
    config = config or ToponymColumnDetectionConfig()
    normalized_pages = [
        [
            ["" if cell is None else str(cell) for cell in column]
            for column in columns
        ]
        for columns in pages
    ]

    if not any(normalized_pages):
        return [{} for _ in normalized_pages]

    if client is None:
        client = create_client(config)

    return classify_pages(client, config, normalized_pages)
