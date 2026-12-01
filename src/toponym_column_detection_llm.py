from functools import lru_cache
from itertools import zip_longest
import orjson as json
import logging
from dataclasses import dataclass, field

from vllm import LLM, SamplingParams
from vllm.sampling_params import StructuredOutputsParams

logger = logging.getLogger(__name__)


@dataclass
class ToponymColumnDetectionConfig:
    # Heuristics to filter columns (defaults from src.toponym_column_detection)
    isdigit_threshold: float = 0.5
    min_cell_len: int = 2
    min_scorable_fraction: float = 0.25
    max_mean_n_words: float = 2.0
    min_mean_alphabetic_value_len: float = 3

    # Model configuration
    model: str = "Qwen/Qwen3.8-27B"
    dtype: str = "auto"
    max_model_len: int = 1024
    gpu_memory_utilization: float = 0.9
    tensor_parallel_size: int = 1
    enable_thinking: bool = False
    temperature: float = 0.0
    max_new_tokens: int = 32
    raise_on_error: bool = False
    max_num_seqs: int = 256
    gdn_prefill_backend: str = "triton"

    # Prompt
    n_cells: int = 20
    skip_empty: bool = True
    max_cell_chars: int = 40
    task_hint: str = ""
    system_prompt: str = (
        "Classify a single OCR-read table column from historical Finnish/Swedish "
        "church migration records (people moving in/out of a parish). "
        "Cells may mix Finnish and Swedish and contain OCR typos, merged/split "
        "words, headers, ditto marks, or occasional stray values.\n"

        "Task: decide if the column's primary purpose is place names (toponyms: "
        "parishes, villages, farms, towns, including inflected/abbreviated forms "
        "like 'Turusta', 'fr. Åbo', 'H:fors').\n"

        "- True if the majority of meaningful cells are toponyms, even with "
        "heavy OCR misspellings or a few stray non-place values.\n"
        "- False if it mainly contains personal names (usually first + last name), "
        "occupations, dates/months/years, numbers, or remarks. "
        "Do not mistake Finnish/Swedish month names for places.\n"
    )
    answer_format: str = (
        "Answer with JSON only: "
        '{'
        '"column_type": "toponyms"|"names"|"dates"|"numbers"|"other", '
        '"is_toponym": true|false'
        '}'
    )
    
    # Constraint decoding to valid JSON
    answer_schema: dict = field(
        default_factory=lambda: {
            "type": "object",
            "properties": {
                "column_type": {
                    "type": "string",
                    "enum": ["toponyms", "names", "dates", "numbers", "other"],
                },
                "is_toponym": {"type": "boolean"},
            },
            "required": ["column_type", "is_toponym"],
            "additionalProperties": False,
        }
    )

    def system_message(self) -> str:
        parts = [self.system_prompt, self.task_hint, self.answer_format]
        return " ".join(
            part.strip() for part in parts if part.strip()
        )

def load_events(path):
    with open(path, "rb") as fp:
        return [json.loads(line) for line in fp if line.strip()]

def transpose_page_table(page_data):
    return [
        list(col) for col in zip_longest(*page_data, fillvalue="")
    ]

@lru_cache(maxsize=None)
def should_score_cell(cell: str, isdigit_threshold=0.5, min_len=2) -> bool:
    """
    Filter out cells that are unlikely to be toponyms regardless of content.
    """
    cell_len = len(cell)
    if cell_len < min_len:
        return False
    if cell.isdigit():
        return False
    if cell.isalpha():
        return True

    if sum(c.isdigit() for c in cell) / cell_len >= isdigit_threshold:
        return False

    return True

def column_mean_value_len(column):
    return sum(map(len, column)) / len(column)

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


def render_column(column: list[str], config: ToponymColumnDetectionConfig) -> str:
    cells = [c.replace("\n", " ").strip() for c in column]
    if config.skip_empty:
        cells = [c for c in cells if c]
    cells = cells[: config.n_cells]
    return "\n".join(
        (c[: config.max_cell_chars] if c else "(empty)") for c in cells
    )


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
        language_model_only=True
    )

def parse_output_text(text: str, config: ToponymColumnDetectionConfig) -> bool:
    try:
        answer = json.loads(text)
        is_toponym = answer["is_toponym"]
        if not isinstance(is_toponym, bool):
            raise TypeError(
                f"expected boolean is_toponym, got "
                f"{type(is_toponym).__name__}"
            )
        logger.debug("llm column_type: %s", answer.get("column_type", ""))
        return is_toponym
    except (json.JSONDecodeError, KeyError, TypeError) as e:
        error = ValueError(f"unparseable answer: {text!r}")

        if config.raise_on_error:
            raise error from e
        logger.warning(
            "column classification failed, treated as non-toponym: %s",
            error
        )
        return False


def classify_columns(
    client: LLM, config: ToponymColumnDetectionConfig, columns: list[list[str]]
) -> list[bool]:
    conversations = [
        [
            {"role": "system", "content": config.system_message()},
            {"role": "user", "content": "Column cells:\n" + render_column(c, config)},
        ]
        for c in columns
    ]
    sampling_params = SamplingParams(
        temperature=config.temperature,
        max_tokens=config.max_new_tokens,
        structured_outputs=StructuredOutputsParams(json=config.answer_schema),
    )
    outputs = client.chat(
        conversations,
        sampling_params,
        chat_template_kwargs={"enable_thinking": config.enable_thinking},
        use_tqdm=False,
    )

    answers = []
    for output in outputs:
        output_text = output.outputs[0].text
        answer = parse_output_text(output_text, config)
        answers.append(answer)

    return answers


def find_toponym_columns_batch(
    pages: list[list[list[str]]],
    config: ToponymColumnDetectionConfig | None = None,
    client: LLM | None = None,
) -> list[list[int]]:
    """
    Toponym column indices for each page, with all columns classified together.

    pages: for each page, its ditto-filled columns,
           e.g. [fill_values(col) for col in transpose_page_table(page_data)].
    """
    config = config or ToponymColumnDetectionConfig()
    pages = [
        [
            ["" if cell is None else str(cell) for cell in col]
            for col in columns
        ]
        for columns in pages
    ]

    candidates = [
        (page_i, col_i)
        for page_i, columns in enumerate(pages)
        for col_i, col in enumerate(columns)
        if is_candidate_column(col, config)
    ]
    result = [[] for _ in pages]
    if not candidates:
        return result

    if client is None:
        client = create_client(config)

    answers = classify_columns(
        client, config, [pages[page_i][col_i] for page_i, col_i in candidates]
    )
    for (page_i, col_i), answer in zip(candidates, answers):
        if answer:
            result[page_i].append(col_i)
    return result


def is_place_category(category: str) -> bool:
    return (
        category == "place"
        or category.startswith("source")
        or category.startswith("destination")
    )


def categorize_toponym_columns(
    toponym_cols: list[int], col_names_categorized: list[str]
) -> list[tuple[int, str]]:
    """
    Pair found columns with the place categories of the page, left to right.
    """
    place_categories = [
        c for c in col_names_categorized if is_place_category(c)
    ]
    if place_categories:
        return list(zip(toponym_cols, place_categories))
    return [
        (
            col_idx, col_names_categorized[col_idx]
            if col_idx < len(col_names_categorized)
            else "unknown",
        )
        for col_idx in toponym_cols
    ]
