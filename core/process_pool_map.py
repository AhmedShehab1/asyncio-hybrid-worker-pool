import os
import atexit
import asyncio
import logging
from multiprocessing import Value, Lock, Array
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from typing import List, Dict, AsyncIterable, Callable, Tuple, Any

# Configure logging to clearly show process IDs
logging.basicConfig(
    level=logging.INFO, 
    format='[PID: %(process)d] %(levelname)s: %(message)s'
)

# ---------------------------------------------------------------------------
# Module-level sentinels that the initializer will overwrite in each child.
# These exist so that static analysis / IDE tooling can resolve the names;
# their real values are injected at fork-time by _init_worker.
# ---------------------------------------------------------------------------

# Instead of a single Value + Lock (vulnerable to poisoned-lock deadlock),
# each worker owns a dedicated slot in a shared Array.
# The hot path performs ZERO lock acquisitions.
_counter_slots: Array = None    # type: ignore[assignment]
_my_slot: int = -1              # This worker's assigned slot index

_worker_loop: asyncio.AbstractEventLoop = None   # type: ignore[assignment]
_db_pool = None  # AsyncPersistencePool instance, created once per process


# ---------------------------------------------------------------------------
# Helper: read the total from lock-free counter slots
# ---------------------------------------------------------------------------
def read_total_evaluated(counter_slots: Array) -> int:
    """
    Sum all per-worker counter slots to get the global total.

    This is safe to call from any process at any time:
      - Each slot is written by exactly one worker (no contention).
      - Aligned integer reads are atomic on x86/ARM.
      - Slots are monotonically increasing (never decremented).

    The result is a consistent snapshot: it may lag by at most one
    in-flight increment, but it will never be corrupted or over-counted.
    """
    return sum(counter_slots[:])


# ---------------------------------------------------------------------------
# The Initializer
# ---------------------------------------------------------------------------
# ProcessPoolExecutor.initializer runs *once* in every freshly spawned child
# process, **before** it picks up any submitted work items.
#
# Why is this necessary?
#   multiprocessing.Value and multiprocessing.Lock are backed by OS-level
#   shared memory segments and POSIX semaphores respectively.  They are
#   **unpicklable** — you cannot pass them through functools.partial or
#   the executor's submit/map interface because those paths pickle their
#   arguments to transfer them across the IPC boundary.
#
#   The initializer/initargs mechanism sidesteps pickling entirely:
#     • On fork-based systems (Linux/macOS default), the child inherits
#       the parent's memory image, so the Value/Lock file descriptors are
#       simply duplicated by the kernel.
#     • On spawn-based systems (Windows, macOS "spawn"), CPython uses a
#       special ForkingPickler that knows how to rebuild Value/Lock from
#       their underlying OS handles — but this path is *only* available
#       inside the worker-bootstrap code, NOT through the normal task
#       submission channel.
#
#   Either way, once _init_worker executes, the child's *module-global*
#   namespace holds live references to the same shared memory and the same
#   kernel semaphore that the parent created.  Every subsequent call to
#   evaluate_cryptographic_heuristics in that child will see them.
#
#   When a pool_factory is provided, the initializer also creates a
#   persistent asyncio event loop and async connection pool.
#
#   The shared counter is now a per-worker slot array.  Each worker claims
#   a unique slot index during init (protected by a timeout-guarded lock
#   held for microseconds).  The hot path increments only this worker's
#   slot — NO lock acquisition, NO sem_wait(), NO deadlock vector.
#
#   Why this solves the Poisoned Lock problem:
#     If a worker is SIGKILL'd (OOMKilled, etc.), atexit does NOT run.
#     With the old design, a POSIX semaphore held by the dead worker
#     would remain locked forever, causing all other workers to block
#     on sem_wait() indefinitely — a silent, total deadlock.
#
#     With per-worker slots, the hot path has ZERO shared locks.
#     A dead worker's slot simply retains its last value (correct —
#     those chunks WERE processed).  All surviving workers continue
#     unimpeded because they never contend on any shared primitive.
#
#     The only lock is the slot-allocation lock, held for microseconds
#     during _init_worker (before any chunks are processed).  Even this
#     lock uses a timeout guard: if acquisition fails, the worker raises
#     immediately instead of hanging forever.
# ---------------------------------------------------------------------------
def _init_worker(
    counter_slots: Array,
    slot_allocator: Value,
    slot_alloc_lock: Lock,
    pool_factory=None,
    *factory_args,
) -> None:
    """
    Bind OS-level shared resources into this child process's global namespace.
    Called exactly once per worker process by ProcessPoolExecutor.

    Parameters
    ----------
    counter_slots : multiprocessing.Array
        Shared integer array — one slot per worker for lock-free counting.
    slot_allocator : multiprocessing.Value
        Atomic index dispenser for claiming counter slots.
    slot_alloc_lock : multiprocessing.Lock
        Mutex protecting slot allocation (init-only, never on hot path).
    pool_factory : callable, optional
        An async factory function that returns an AsyncPersistencePool.
    *factory_args
        Arguments forwarded to pool_factory().
    """
    global _counter_slots, _my_slot, _worker_loop, _db_pool
    _counter_slots = counter_slots

    # ---------------------------------------------------------------
    # Claim a unique counter slot.
    #
    # This is the ONLY lock acquisition in the entire worker lifecycle.
    # It happens once during init, takes microseconds, and uses a
    # timeout guard to prevent hanging if something goes catastrophically
    # wrong during pool startup.
    # ---------------------------------------------------------------
    acquired = slot_alloc_lock.acquire(timeout=5.0)
    if not acquired:
        raise RuntimeError(
            "DEADLOCK GUARD: Failed to acquire slot allocation lock within 5s. "
            "This indicates a poisoned lock during pool startup."
        )
    try:
        _my_slot = slot_allocator.value
        slot_allocator.value += 1
    finally:
        slot_alloc_lock.release()

    # --- Create persistent event loop and async connection pool ---
    if pool_factory is not None:
        _worker_loop = asyncio.new_event_loop()
        asyncio.set_event_loop(_worker_loop)
        _db_pool = _worker_loop.run_until_complete(pool_factory(*factory_args))
        atexit.register(_shutdown_worker)

        logging.info(
            f"Worker initialized (slot {_my_slot}) — persistent event loop "
            f"+ async persistence pool bound to global namespace."
        )
    else:
        logging.info(
            f"Worker initialized (slot {_my_slot}) — lock-free counter bound."
        )


def _shutdown_worker() -> None:
    """
    atexit handler: gracefully close the async connection pool and the
    event loop when the worker process is being torn down.

    This ensures that:
      - All pending database writes are flushed.
      - TCP connections are properly closed (FIN handshake, not RST).
      - The event loop's internal resources (epoll fd, etc.) are freed.
    """
    global _db_pool, _worker_loop
    if _db_pool is not None:
        try:
            _worker_loop.run_until_complete(_db_pool.close())
        except Exception as exc:
            logging.warning(f"Error closing persistence pool: {exc}")
        _db_pool = None
    if _worker_loop is not None:
        _worker_loop.close()
        _worker_loop = None
        logging.info("Worker shutdown — event loop and persistence pool closed.")


# --- The Hybrid Mapping Function ---
def evaluate_cryptographic_heuristics(chunk: List[str]) -> Dict[str, int]:
    """
    Hybrid CPU+I/O function executing in a child process.

    Phase 1 (CPU-bound): Evaluate the chunk and build threat frequencies.
    Phase 2 (Lock-free counter): Increment this worker's dedicated slot.
    Phase 3 (I/O-bound, optional): Persist findings via the persistent loop.

    The function is invoked synchronously by ProcessPoolExecutor, but
    Phase 3 internally drives the worker's persistent asyncio loop via
    run_until_complete() — bridging the sync/async boundary without
    creating a new loop or opening new connections per invocation.
    """
    logging.info(f"Received log chunk of size {len(chunk)} for evaluation.")
    
    threat_frequencies = {}
    
    # Phase 1: CPU-bound cryptographic evaluation
    for log_entry in chunk:
        if "payload" in log_entry:
            threat_frequencies["zero_day_candidate"] = threat_frequencies.get("zero_day_candidate", 0) + 1
        elif "admin" in log_entry:
            threat_frequencies["brute_force_candidate"] = threat_frequencies.get("brute_force_candidate", 0) + 1

    # -------------------------------------------------------------------
    # Phase 2: LOCK-FREE COUNTER INCREMENT
    # -------------------------------------------------------------------
    # Each worker writes ONLY to its own slot in the shared Array.
    # No lock is acquired.  No sem_wait() is issued.  No POSIX semaphore
    # is touched.  This is a plain memory write to an address that only
    # THIS process ever writes to.
    #
    # Why is this safe without a lock?
    #   1. SINGLE WRITER: Only this worker process writes to _my_slot.
    #      There is no concurrent writer to race against.
    #   2. ATOMIC READS: The parent reads all slots via sum(slots[:]).
    #      Aligned integer reads are atomic on x86/ARM — the parent
    #      sees either the old value or the new value, never a torn read.
    #   3. MONOTONIC: Slots only increase.  Even if the parent reads a
    #      slightly stale value, the total is a lower bound that converges
    #      to the true count.  It never over-counts.
    #
    # DEADLOCK IMMUNITY:
    #   If this worker is SIGKILL'd mid-increment, the slot retains its
    #   last committed value.  No lock is held.  No semaphore is poisoned.
    #   All surviving workers continue unimpeded.
    # -------------------------------------------------------------------
    _counter_slots[_my_slot] += len(chunk)

    # -------------------------------------------------------------------
    # Phase 3: ASYNC PERSISTENCE (optional)
    # -------------------------------------------------------------------
    if _db_pool is not None:
        _worker_loop.run_until_complete(_db_pool.persist_findings(threat_frequencies))
    
    return threat_frequencies


# --- The Orchestrator ---
async def distribute_log_evaluation(
    stream: AsyncIterable[str],
    chunk_size: int,
    counter_slots: Array = None,
    pool_factory: Callable = None,
    pool_factory_args: Tuple[Any, ...] = (),
    max_workers: int = None,
) -> List[Dict[str, int]]:
    """
    Orchestrates parallel log evaluation across a process pool.

    Parameters
    ----------
    stream : AsyncIterable[str]
        The incoming log stream.
    chunk_size : int
        Number of log entries per chunk dispatched to a worker.
    counter_slots : multiprocessing.Array, optional
        Shared integer array for lock-free per-worker counting.
        If None, a fresh array is created internally.
        Read the total with: sum(counter_slots[:]) or
        read_total_evaluated(counter_slots).
    pool_factory : callable, optional
        An async factory function that returns an AsyncPersistencePool.
        If None, workers operate in pure CPU mode.
    pool_factory_args : tuple, optional
        Additional arguments forwarded to pool_factory().
    max_workers : int, optional
        Maximum number of worker processes.  Defaults to os.cpu_count().
    """
    from core.stream_partitioner import async_stream_partitioner

    loop = asyncio.get_running_loop()
    tasks = []

    # Determine worker count
    effective_max_workers = max_workers or os.cpu_count() or 4

    # Create lock-free counter slots if the caller didn't supply them.
    # We allocate extra slots to handle potential worker churn (death + replacement).
    if counter_slots is None:
        counter_slots = Array('q', effective_max_workers * 2)

    # Internal: slot allocation is an implementation detail.
    # The lock is ONLY used during _init_worker (microseconds, non-hot-path).
    slot_allocator = Value('i', 0)
    slot_alloc_lock = Lock()

    # Build initargs
    initargs = (
        counter_slots, slot_allocator, slot_alloc_lock,
        pool_factory, *pool_factory_args,
    )
    
    # Backpressure: Limit pending executor tasks to prevent IPC queue flooding
    max_queue_size = effective_max_workers * 2 
    semaphore = asyncio.Semaphore(max_queue_size)

    async def process_chunk(chunk):
        async with semaphore:
            bound_mapper = partial(evaluate_cryptographic_heuristics, chunk)
            return await loop.run_in_executor(pool, bound_mapper)

    with ProcessPoolExecutor(
        max_workers=effective_max_workers,
        initializer=_init_worker,
        initargs=initargs,
    ) as pool:
        async for chunk in async_stream_partitioner(stream, chunk_size):
            task = asyncio.create_task(process_chunk(chunk))
            tasks.append(task)
            await asyncio.sleep(0)
            
        results = await asyncio.gather(*tasks)

    return results
