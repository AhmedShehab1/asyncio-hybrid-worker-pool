import unittest
import asyncio
import time
from core.process_pool_map import distribute_log_evaluation

# Mocking a slow, heavily blocking simulated CPU task for the pool
def evaluate_cryptographic_heuristics(chunk: list) -> dict:
    import time
    time.sleep(0.1)  # Simulate expensive CPU work
    return {"zero_day": len(chunk)}

# Mocking an async stream that yields rapidly
async def mock_async_log_stream(total: int):
    for i in range(total):
        yield f"payload_{i}"

class TestEventLoopVitality(unittest.IsolatedAsyncioTestCase):
    
    async def test_heartbeat_survives_dispatch_spike(self):
        """
        Proves the main event loop remains responsive during heavy IPC dispatch.
        """
        # Test parameters
        TOTAL_LOGS = 10_000
        CHUNK_SIZE = 100
        HEARTBEAT_INTERVAL = 0.01  # 10ms target tick rate
        
        heartbeat_ticks = 0
        is_running = True

        async def heartbeat_monitor():
            nonlocal heartbeat_ticks
            while is_running:
                await asyncio.sleep(HEARTBEAT_INTERVAL)
                heartbeat_ticks += 1

        # 1. Start the heartbeat monitor in the background
        monitor_task = asyncio.create_task(heartbeat_monitor())
        
        # 2. Start the stopwatch
        start_time = time.perf_counter()
        
        # 3. Fire the heavy ingestion orchestrator
        stream = mock_async_log_stream(TOTAL_LOGS)
        await distribute_log_evaluation(stream, CHUNK_SIZE)
        
        # 4. Stop the clock and the monitor
        elapsed_time = time.perf_counter() - start_time
        is_running = False
        await monitor_task
        
        # 5. The Mathematical Proof
        # If the loop was perfectly unblocked, we expect exactly: elapsed_time / HEARTBEAT_INTERVAL ticks.
        # We allow a generous 30% margin of error for standard async scheduling overhead,
        # but if a synchronous block occurred, we would see a massive drop (e.g., 90% fewer ticks).
        
        expected_ticks = elapsed_time / HEARTBEAT_INTERVAL
        acceptable_minimum_ticks = expected_ticks * 0.70
        
        self.assertGreater(
            heartbeat_ticks, 
            acceptable_minimum_ticks,
            f"FAIL: Event loop was blocked! Expected ~{expected_ticks:.0f} ticks in {elapsed_time:.2f}s, "
            f"but only got {heartbeat_ticks}. The main thread was held hostage."
        )
        
        print(f"\n[PASS] Event Loop Vitality: {heartbeat_ticks} ticks recorded over {elapsed_time:.2f}s.")

if __name__ == '__main__':
    unittest.main()
