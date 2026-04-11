import json
import re
from typing import Any

from src.core.utils.logger import get_logger

logger = get_logger("pro-exp-con")


def extract_json_from_text(*, input_text: str) -> Any:
    """
    Extract JSON content from the input text.

    The input text should contain JSON content enclosed in triple backticks (```json ... ```).

    Args:
        input_text (str): The text containing JSON content.

    Returns:
        Any: The extracted JSON content.
    """
    # Use regex to find the JSON content within the input text
    # Since QWEN model tends to be very verbose and sometimes repeat the prompt instruction (in which we instruct with
    # the following notation) we rather to extract all occurrences and select the longest (expected to be the expected
    # answer).
    json_pattern = re.findall(r"```json(.*?)```", input_text, re.DOTALL)

    if json_pattern:
        if len(json_pattern) > 1:
            logger.warning(
                "Response contains more than one ```json(.*?)``` element. Selected is the longest"
            )
        json_string = str(max(json_pattern, key=len))
        json_string = json_string.replace("\t", " ")
        return json.loads(json_string)
    elif input_text.strip().startswith("{"):
        return json.loads(input_text)
    else:
        raise json.JSONDecodeError(
            "No JSON content found in the input text.", "Not printing response", 0
        )
