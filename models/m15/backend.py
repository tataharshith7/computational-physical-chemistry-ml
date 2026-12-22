"""Bound CPU parallelism before importing numerical libraries."""
import os


def threads():
    n = int(os.getenv('M15_THREADS', '8'))
    if not 1 <= n <= 8:
        raise ValueError('M15_THREADS must be between 1 and 8')
    return n
