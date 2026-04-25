import os
import itertools
from typing import AsyncIterable, TypeVar, List

T = TypeVar('T')

def calculate_stream_chunk_size(target_bytes_per_chunk: int, avg_log_size_bytes: int = 256) -> int:
    """
    Dynamically calculates chunk size for a continuous stream.
    Optimizes for L3 cache sizes and IPC serialization limits rather than total dataset size.
    """
    cores = os.cpu_count() or 4
    # Example: Target 5MB chunks to keep IPC serialization blazing fast and avoid pipe limits
    items_per_chunk = target_bytes_per_chunk // avg_log_size_bytes
    return max(1, items_per_chunk)

async def async_stream_partitioner(stream: AsyncIterable[str], chunk_size: int):
    """
    Asynchronously yields chunks. If the underlying network stream blocks,
    this yields control back to the event loop.
    """
    chunk = []
    async for item in stream:
        chunk.append(item)
        if len(chunk) == chunk_size:
            yield chunk
            chunk = []
    if chunk:
        yield chunk


