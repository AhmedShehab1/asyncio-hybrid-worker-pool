import tracemalloc
import unittest
from core.stream_partitioner import stream_partitioner

def mock_log_stream(total_items: int):
    """
    A pure generator simulating a massive stream of network logs.
    Yields data lazily to simulate an incoming network socket.
    """
    for i in range(total_items):
        yield f"192.168.1.{i%255} - - [23/Apr/2026:17:45:30 +0200] 'GET /payload HTTP/1.1' 200 {i}"

class TestStreamPartitioner(unittest.TestCase):
    
    def test_memory_consumption_is_o1(self):
        # Simulating millions of logs (representing gigabytes of network traffic)
        TOTAL_LOGS = 5_000_000 
        CHUNK_SIZE = 10_000
        
        # Start the memory tracker
        tracemalloc.start()
        
        stream = mock_log_stream(TOTAL_LOGS)
        partitions = stream_partitioner(stream, CHUNK_SIZE)
        
        # 1. Warm up the generator to establish baseline working memory
        for _ in range(5):
            next(partitions)
            
        # 2. Take Snapshot A (Baseline)
        snapshot_a = tracemalloc.take_snapshot()
        
        # 3. Simulate heavy ingestion: Consume 100 more chunks (1,000,000 logs)
        for _ in range(100):
            next(partitions)
            
        # 4. Take Snapshot B (Post-Ingestion)
        snapshot_b = tracemalloc.take_snapshot()
        tracemalloc.stop()
        
        # 5. Calculate the difference in memory allocation
        stats = snapshot_b.compare_to(snapshot_a, 'lineno')
        total_diff_kb = sum(stat.size_diff for stat in stats) / 1024
        
        # 6. Assert memory growth is effectively zero 
        # (allowing a 50KB tolerance for Python's internal generator state overhead)
        self.assertLess(
            total_diff_kb, 
            50.0, 
            f"FAIL: Memory grew by {total_diff_kb:.2f} KB. The partitioner is not O(1)."
        )

if __name__ == '__main__':
    unittest.main()
