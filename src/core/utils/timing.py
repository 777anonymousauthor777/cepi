"""
This module contains the timing decorator
"""

import time

from src.core.utils.logger import get_logger

logger = get_logger("pro-exp-con")


def timing(func):
    """
    When used on a function/method, it's logs the execution time of such function/method
    :param func:
    :return:
    """

    def wrapper(*args, **kwargs):
        start_time = time.time()  # Start time
        result = func(*args, **kwargs)
        end_time = time.time()  # End time

        # Calculate elapsed time
        elapsed_time = end_time - start_time

        # Convert to human-readable format: HH:mm:ss
        hours, rem = divmod(elapsed_time, 3600)
        minutes, seconds = divmod(rem, 60)
        readable_time = f"{int(hours):02}:{int(minutes):02}:{int(seconds):02}"

        logger.info("[TIMER] %s executed in %s", func.__qualname__, readable_time)
        return result

    return wrapper
