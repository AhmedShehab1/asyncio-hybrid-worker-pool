"""
core/persistence.py — Async Persistence Layer for Project Aegis

Provides an abstract async persistence interface and a concrete mock
implementation.  The mock simulates async I/O latency and uses
multiprocessing.Value to expose write counts across process boundaries
for test assertions.

In production, the factory function would be swapped to return an
asyncpg-backed pool — the worker code in process_pool_map.py would
require zero changes.
"""

import asyncio
import logging
from abc import ABC, abstractmethod
from multiprocessing import Value, Lock
from typing import Dict

logging.basicConfig(
    level=logging.INFO,
    format='[PID: %(process)d] %(levelname)s: %(message)s'
)


# ---------------------------------------------------------------------------
# Abstract Base — the contract every persistence backend must satisfy
# ---------------------------------------------------------------------------
class AsyncPersistencePool(ABC):
    """
    Abstract async persistence pool.

    Concrete implementations wrap a connection pool to a distributed
    database (e.g. asyncpg.Pool for PostgreSQL).  The pool is created
    once per worker process and reused for the lifetime of that process.
    """

    @abstractmethod
    async def persist_findings(self, findings: Dict[str, int]) -> None:
        """Persist a single chunk's threat-frequency map to the database."""
        ...

    @abstractmethod
    async def close(self) -> None:
        """Gracefully release all connections in the pool."""
        ...


# ---------------------------------------------------------------------------
# Mock Implementation — for integration testing without a real database
# ---------------------------------------------------------------------------
class MockAsyncPersistencePool(AsyncPersistencePool):
    """
    In-memory mock that simulates async database writes.

    - Introduces artificial latency (asyncio.sleep) to mimic network I/O.
    - Increments a *shared* multiprocessing.Value on every write so the
      parent process can observe the total write count across all workers.
    - Tracks its own closed state for lifecycle assertions.

    Parameters
    ----------
    write_counter : multiprocessing.Value
        Shared integer incremented on each persist call.
    write_lock : multiprocessing.Lock
        Mutex protecting the write counter.
    """

    def __init__(self, write_counter: Value, write_lock: Lock) -> None:
        self._write_counter = write_counter
        self._write_lock = write_lock
        self._is_closed = False
        logging.info("MockAsyncPersistencePool created — simulating asyncpg.Pool.")

    async def persist_findings(self, findings: Dict[str, int]) -> None:
        """
        Simulate an async database INSERT.

        The asyncio.sleep(0.001) yields control back to the event loop
        exactly as a real network round-trip would, proving the loop is
        alive and functional inside the worker process.
        """
        if self._is_closed:
            raise RuntimeError("Cannot persist — pool is closed.")

        # Simulate network I/O latency (1ms)
        await asyncio.sleep(0.001)

        # Atomically record the write in shared memory
        with self._write_lock:
            self._write_counter.value += 1

        logging.info(f"Persisted findings: {findings}")

    async def close(self) -> None:
        """Mark the pool as closed.  In production: drain connections."""
        self._is_closed = True
        logging.info("MockAsyncPersistencePool closed.")


# ---------------------------------------------------------------------------
# Factory Function — MUST be module-level for picklability
# ---------------------------------------------------------------------------
# This function is passed through ProcessPoolExecutor's initargs.
# On spawn-based systems, initargs are serialised via ForkingPickler,
# which can handle multiprocessing.Value/Lock but requires the callable
# itself to be a module-level function (lambdas and closures are not
# picklable).
#
# In production you would swap this for:
#
#   async def create_asyncpg_pool(dsn: str) -> asyncpg.Pool:
#       return await asyncpg.create_pool(dsn=dsn, min_size=2, max_size=10)
#
# and pass the DSN string through factory_args.
# ---------------------------------------------------------------------------
async def create_mock_pool(write_counter: Value, write_lock: Lock) -> MockAsyncPersistencePool:
    """
    Async factory that creates a MockAsyncPersistencePool.

    This is an async function because real pool creation (e.g.
    asyncpg.create_pool) is inherently asynchronous — it opens TCP
    connections to the database during initialisation.  Keeping the
    mock async ensures the worker's run_until_complete() path is
    exercised identically to production.
    """
    return MockAsyncPersistencePool(write_counter, write_lock)
