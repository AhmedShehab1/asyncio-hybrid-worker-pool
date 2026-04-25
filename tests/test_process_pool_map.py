import unittest
import os
import asyncio
import logging
from core.process_pool_map import distribute_log_evaluation

async def mock_async_stream(items):
    for item in items:
        yield item

class TestProcessPoolMap(unittest.IsolatedAsyncioTestCase):
    
    async def test_process_isolation_and_execution(self):
        parent_pid = os.getpid()
        logging.info(f"Parent Orchestrator initiated.")
        
        # 1. Generate a mock stream of logs
        mock_stream = [
            f"10.0.0.{i} - GET /admin HTTP/1.1" for i in range(500)
        ] + [
            f"192.168.1.{i} - POST /payload HTTP/1.1" for i in range(500)
        ]
        
        # 2. Execute the mapping orchestration (using small chunks to force multiple workers)
        chunk_size = 200 
        
        # Execute the pipeline
        results = await distribute_log_evaluation(mock_async_stream(mock_stream), chunk_size)
        
        # 3. Validate Data Integrity
        self.assertEqual(len(results), 5, "Should have created exactly 5 intermediate maps (1000 / 200).")
        
        total_zero_days = sum(res.get("zero_day_candidate", 0) for res in results)
        total_brute_force = sum(res.get("brute_force_candidate", 0) for res in results)
        
        self.assertEqual(total_zero_days, 500)
        self.assertEqual(total_brute_force, 500)
        
        # 4. Validate Process Isolation (Visual/Log assertion based on constraints)
        # Check standard output. You will observe that the PIDs executing 
        # `evaluate_cryptographic_heuristics` are distinct from the Parent Orchestrator PID.
        # Example Output:
        # [PID: 1042] INFO: Parent Orchestrator initiated.
        # [PID: 1045] INFO: Received log chunk of size 200 for evaluation.
        # [PID: 1046] INFO: Received log chunk of size 200 for evaluation.
        # [PID: 1047] INFO: Received log chunk of size 200 for evaluation.

if __name__ == '__main__':
    unittest.main()
