"""
Test Suite: IPC and Synchronized State 

Proves that:
  1. The lock-free per-worker counter accurately reflects the total number
     of payloads evaluated across ALL child processes.
  2. No increments are lost — even under heavy contention with many small chunks.
"""

import unittest
import asyncio
from multiprocessing import Array

from core.process_pool_map import distribute_log_evaluation, read_total_evaluated


# --- Helper: async stream from a plain iterable ---
async def mock_async_stream(items):
    for item in items:
        yield item


class TestIPCSharedState(unittest.IsolatedAsyncioTestCase):

    async def test_shared_counter_totals_all_payloads(self):
        """
        Dispatches 1 000 log entries across multiple workers and asserts that
        the lock-free counter records exactly 1 000 — proving every child process
        successfully incremented its own slot in the shared Array.
        """
        TOTAL_LOGS = 1_000
        CHUNK_SIZE = 100  # → 10 chunks → high contention

        mock_logs = [f"10.0.0.{i} - GET /payload HTTP/1.1" for i in range(TOTAL_LOGS)]

        # Create the shared counter slots in the parent so we can inspect them
        counter_slots = Array('q', 20)

        results = await distribute_log_evaluation(
            stream=mock_async_stream(mock_logs),
            chunk_size=CHUNK_SIZE,
            counter_slots=counter_slots,
        )

        # ---- Assertion 1: Data integrity ----
        total_zero_days = sum(r.get("zero_day_candidate", 0) for r in results)
        self.assertEqual(total_zero_days, TOTAL_LOGS)

        # ---- Assertion 2: Lock-free counter correctness ----
        total = read_total_evaluated(counter_slots)
        self.assertEqual(
            total,
            TOTAL_LOGS,
            f"COUNTER MISMATCH: total is {total}, expected {TOTAL_LOGS}. "
            f"Lost {TOTAL_LOGS - total} increments.",
        )

    async def test_counter_survives_mixed_workload(self):
        """
        Sends a heterogeneous stream in small chunks to maximise scheduling
        interleaving across workers.
        """
        admin_logs = [f"10.0.0.{i} - GET /admin HTTP/1.1" for i in range(300)]
        payload_logs = [f"192.168.1.{i} - POST /payload HTTP/1.1" for i in range(700)]
        all_logs = admin_logs + payload_logs  # 1 000 total

        CHUNK_SIZE = 50  # 20 chunks → very high contention

        counter_slots = Array('q', 20)

        results = await distribute_log_evaluation(
            stream=mock_async_stream(all_logs),
            chunk_size=CHUNK_SIZE,
            counter_slots=counter_slots,
        )

        total_brute = sum(r.get("brute_force_candidate", 0) for r in results)
        total_zero = sum(r.get("zero_day_candidate", 0) for r in results)

        self.assertEqual(total_brute, 300)
        self.assertEqual(total_zero, 700)

        total = read_total_evaluated(counter_slots)
        self.assertEqual(
            total,
            1_000,
            f"COUNTER MISMATCH: total is {total}, expected 1000.",
        )

    async def test_counter_is_zero_on_empty_stream(self):
        """Edge case: an empty stream should leave the counter untouched."""
        counter_slots = Array('q', 20)

        results = await distribute_log_evaluation(
            stream=mock_async_stream([]),
            chunk_size=100,
            counter_slots=counter_slots,
        )

        self.assertEqual(results, [])
        self.assertEqual(read_total_evaluated(counter_slots), 0)


if __name__ == '__main__':
    unittest.main()
