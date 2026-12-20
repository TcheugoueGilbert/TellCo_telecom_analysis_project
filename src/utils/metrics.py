"""
Performance metrics and tracking utilities.
"""

import functools
import os
import time
from typing import Callable

import psutil

from .logger import logger


def track_performance(func: Callable) -> Callable:
    """
    Decorator to track function execution time and memory usage.

    Args:
        func: Function to decorate

    Returns:
        Wrapped function with performance tracking
    """

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        process = psutil.Process(os.getpid())
        start_time = time.time()
        start_memory = process.memory_info().rss / 1024 / 1024  # MB

        logger.debug(f"Starting {func.__name__}...")

        result = func(*args, **kwargs)

        end_time = time.time()
        end_memory = process.memory_info().rss / 1024 / 1024  # MB

        execution_time = end_time - start_time
        memory_used = end_memory - start_memory

        logger.info(
            f"{func.__name__} completed in {execution_time:.2f}s, "
            f"memory delta: {memory_used:.2f} MB"
        )

        return result

    return wrapper


def estimate_complexity(n_samples: int) -> dict:
    """
    Estimate time and memory complexity for different data sizes.

    Args:
        n_samples: Current number of samples

    Returns:
        Dictionary with complexity estimates
    """
    factors = [10, 1000, 100000, 1000000]
    estimates = {}

    for factor in factors:
        scaled_n = n_samples * factor
        estimates[f"{factor}x"] = {
            "time_estimate": f"~{scaled_n * 1e-6:.2f} seconds",
            "memory_estimate": f"~{scaled_n * 1e-3:.2f} MB",
            "samples": scaled_n,
        }

    return estimates
