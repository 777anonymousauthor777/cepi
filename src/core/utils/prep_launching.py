import shutil
from pathlib import Path

from src.core.utils.timed_input import timed_input


def prep_launching(
    output_path: str,
    input_path: str,
):
    """
    Args:
        output_path (str): output path of the run
        input_path (str): input path of the run
    returns:
        None
    """
    output_path = Path(output_path)
    input_path = Path(input_path)
    try:
        output_files = list(output_path.rglob("*.*"))
    except FileNotFoundError:
        output_files = []

    if len(output_files) != 0:
        user_input = timed_input(
            prompt=f"Vuoi ripartire dal run precedente attualmente in {output_path}?",
            timeout=5,
            default="Y",
        )
        if user_input.lower() == "y":
            shutil.rmtree(input_path, ignore_errors=True)
            for file_src in output_files:
                file_dst = input_path / file_src.relative_to(output_path)
                file_dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy(src=file_src, dst=file_dst)
