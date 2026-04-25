# Asyncio Hybrid Worker Pool

This project provides a robust, high-performance hybrid worker pool combining multiprocessing with asyncio. It is designed to efficiently handle mixed workloads—both CPU-bound and I/O-bound—by dedicating a process per CPU core while running an asynchronous event loop within each process.

## Key Features

1. **Hybrid Process/Asyncio Workers**
   - **Process per Core, Async per Process:** Achieves maximum CPU utilization for compute-heavy tasks while efficiently managing I/O bound tasks using `asyncio` inside each process.
   - **Persistent Event Loops & Connection Pools:** Establishes a persistent `asyncio` event loop and database/connection pool per worker process during initialization. This prevents connection exhaustion and avoids the overhead of reconnecting per-task.
   - **Bypassing the Pickle Barrier:** Worker initialization functions and database connections are instantiated directly inside the child processes, bypassing multiprocessing's typical serialization constraints.

2. **Lock-Free Synchronized State & Metrics (IPC)**
   - **Lock-Free Per-Worker Counters:** Eliminates the use of shared `multiprocessing.Lock` on performance-critical hot paths. Each worker is assigned a dedicated slot in a shared `ctypes` array, enabling lock-free metric increments.
   - **High-Performance Aggregation:** The master process aggregates these per-worker counter slots on demand (e.g., summing total processed items or errors) without stalling the workers, eliminating lock contention completely.

3. **Robust Architecture & Poisoned Lock Recovery**
   - **Resilience:** Protects against production deadlocks caused by "poisoned" locks (e.g., when a worker process is unexpectedly killed while holding a lock). Since hot paths use lock-free metrics, the system remains unaffected by such failures.
   - **Graceful Shutdowns:** Properly cleans up process-local resources and shuts down persistent event loops when the pool is closed.

## Architecture

* **`core/`**: Contains the primary framework implementation.
  * `process_pool_map.py`: The hybrid executor logic, IPC setup, and worker lifecycle management.
  * `persistence.py` & `shared.py`: Support components for persistence and state tracking.
* **`tests/`**: Comprehensive test suites verifying the robustness of the pool.
  * Tests for IPC shared state.
  * Tests for hybrid worker capabilities and backpressure.
  * Tests for poisoned lock recovery.

## Getting Started

### Prerequisites
- Python 3.9+ (or newer)
- Ensure all dependencies from `pyproject.toml` or `uv.lock` (if present) are installed.

### Running Tests
Execute the tests using standard `unittest`:
```bash
python3 -m unittest discover -s tests
```

## How It Works Under the Hood

The architecture uses `concurrent.futures.ProcessPoolExecutor` as the baseline. To support asynchronous behavior:
- An initializer function sets up a new `asyncio.new_event_loop()`.
- An async connection pool (or any arbitrary async object) is created and cached locally per worker process.
- The `ProcessPoolExecutor` wraps chunked processing tasks using `run_until_complete()`, creating a seamless bridge between synchronous multiprocessing boundaries and the process-local asynchronous world.

This architecture has been thoroughly tested against scenarios with concurrent metric updates and simulated worker crashes to ensure flawless production viability.
