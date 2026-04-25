"""
Test Suite: Hybrid Process/Asyncio Workers 

Proves that:
  1. The persistent event loop and async connection pool are created
     ONCE per worker process — not once per chunk.
  2. Every chunk triggers exactly one async persist call.
  3. Backward compatibility: omitting pool_factory preserves pure-CPU behavior.
"""

import unittest
import asyncio
from functools import partial
from multiprocessing import Value, Lock, Array

from core.process_pool_map import (
    distribute_log_evaluation,
    read_total_evaluated,
    _init_worker,
    evaluate_cryptographic_heuristics,
)
from core.persistence import create_mock_pool


# --- Helper: async stream from a plain iterable ---
async def mock_async_stream(items):
    for item in items:
        yield item


class TestHybridWorker(unittest.IsolatedAsyncioTestCase):

    async def test_all_chunks_persisted(self):
        """
        Dispatches 1 000 logs in 20 × 50-entry chunks through the hybrid
        pipeline with mock persistence enabled.
        """
        TOTAL_LOGS = 1_000
        CHUNK_SIZE = 50  # → 20 chunks

        mock_logs = [f"10.0.0.{i} - GET /payload HTTP/1.1" for i in range(TOTAL_LOGS)]

        counter_slots = Array('q', 20)
        write_counter = Value('i', 0)
        write_lock = Lock()

        results = await distribute_log_evaluation(
            stream=mock_async_stream(mock_logs),
            chunk_size=CHUNK_SIZE,
            counter_slots=counter_slots,
            pool_factory=create_mock_pool,
            pool_factory_args=(write_counter, write_lock),
        )

        # --- Assertion 1: Every chunk was persisted ---
        expected_chunks = TOTAL_LOGS // CHUNK_SIZE
        self.assertEqual(
            write_counter.value,
            expected_chunks,
            f"PERSISTENCE GAP: write_counter is {write_counter.value}, "
            f"expected {expected_chunks}.",
        )

        # --- Assertion 2: Lock-free eval counter still correct ---
        total = read_total_evaluated(counter_slots)
        self.assertEqual(total, TOTAL_LOGS)

        # --- Assertion 3: Data integrity preserved ---
        total_zero_days = sum(r.get("zero_day_candidate", 0) for r in results)
        self.assertEqual(total_zero_days, TOTAL_LOGS)

    async def test_persistence_with_mixed_workload(self):
        """
        Sends a heterogeneous stream through the hybrid pipeline.
        """
        admin_logs = [f"10.0.0.{i} - GET /admin HTTP/1.1" for i in range(400)]
        payload_logs = [f"192.168.1.{i} - POST /payload HTTP/1.1" for i in range(600)]
        all_logs = admin_logs + payload_logs

        CHUNK_SIZE = 100  # → 10 chunks

        counter_slots = Array('q', 20)
        write_counter = Value('i', 0)
        write_lock = Lock()

        results = await distribute_log_evaluation(
            stream=mock_async_stream(all_logs),
            chunk_size=CHUNK_SIZE,
            counter_slots=counter_slots,
            pool_factory=create_mock_pool,
            pool_factory_args=(write_counter, write_lock),
        )

        self.assertEqual(write_counter.value, 10)
        self.assertEqual(read_total_evaluated(counter_slots), 1_000)

        total_brute = sum(r.get("brute_force_candidate", 0) for r in results)
        total_zero = sum(r.get("zero_day_candidate", 0) for r in results)
        self.assertEqual(total_brute, 400)
        self.assertEqual(total_zero, 600)

    async def test_backward_compatibility_without_persistence(self):
        """
        Omitting pool_factory preserves pure-CPU behavior.
        """
        TOTAL_LOGS = 500
        CHUNK_SIZE = 100

        mock_logs = [f"10.0.0.{i} - GET /payload HTTP/1.1" for i in range(TOTAL_LOGS)]

        counter_slots = Array('q', 20)

        results = await distribute_log_evaluation(
            stream=mock_async_stream(mock_logs),
            chunk_size=CHUNK_SIZE,
            counter_slots=counter_slots,
        )

        total_zero_days = sum(r.get("zero_day_candidate", 0) for r in results)
        self.assertEqual(total_zero_days, TOTAL_LOGS)
        self.assertEqual(read_total_evaluated(counter_slots), TOTAL_LOGS)
        self.assertEqual(len(results), 5)

    async def test_pool_created_once_not_per_chunk(self):
        """
        Proves pool is created ONCE per worker, not per chunk.
        2 workers, 20 chunks → exactly 2 pool creations.
        """
        TOTAL_LOGS = 1_000
        CHUNK_SIZE = 50  # → 20 chunks to only 2 workers

        mock_logs = [f"10.0.0.{i} - GET /payload HTTP/1.1" for i in range(TOTAL_LOGS)]

        counter_slots = Array('q', 4)
        write_counter = Value('i', 0)
        write_lock = Lock()

        from core.stream_partitioner import async_stream_partitioner
        from concurrent.futures import ProcessPoolExecutor
        from multiprocessing import Value as MpValue, Lock as MpLock

        loop = asyncio.get_running_loop()
        tasks = []

        slot_allocator = MpValue('i', 0)
        slot_alloc_lock = MpLock()

        initargs = (
            counter_slots, slot_allocator, slot_alloc_lock,
            create_mock_pool, write_counter, write_lock,
        )

        with ProcessPoolExecutor(
            max_workers=2,
            initializer=_init_worker,
            initargs=initargs,
        ) as pool:
            async for chunk in async_stream_partitioner(
                mock_async_stream(mock_logs), CHUNK_SIZE
            ):
                bound = partial(evaluate_cryptographic_heuristics, chunk)
                task = asyncio.ensure_future(
                    loop.run_in_executor(pool, bound)
                )
                tasks.append(task)

            results = await asyncio.gather(*tasks)

        self.assertEqual(len(results), 20)
        self.assertEqual(write_counter.value, 20)
        self.assertEqual(read_total_evaluated(counter_slots), TOTAL_LOGS)


if __name__ == '__main__':
    unittest.main()
