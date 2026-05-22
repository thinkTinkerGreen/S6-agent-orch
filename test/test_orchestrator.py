import unittest
import shutil
import asyncio
from pathlib import Path
from agent6 import Agent6Orchestrator

class TestMainOrchestratorLoopArchitecture(unittest.IsolatedAsyncioTestCase):

    def setUp(self) -> None:
        """Isolate staging environment footprints before running each test case."""
        self.test_prefix = "state_test_orchestrator"
        self.orchestrator = Agent6Orchestrator(storage_prefix=self.test_prefix)

    def tearDown(self) -> None:
        """Clean temporary test storage tracking spaces completely post-run."""
        test_path = Path(self.test_prefix)
        if test_path.exists():
            shutil.rmtree(test_path)

    async def test_end_to_end_loop_progression(self) -> None:
        """Verify that the full 5-agent system coordinates, logs, and solves composite prompts."""
        query = "Hey assistant, remind me to wish John on his birthday next week and also book a table for 2 near his office at 7 PM."
        
        # Execute the complete loop pipeline step
        final_conclusion = await self.orchestrator.run(query)
        
        # Assertions confirming cross-agent system performance
        self.assertIsNotNone(final_conclusion)
        self.assertIn("John", final_conclusion)
        self.assertIn("RES-991", final_conclusion)
        
        # Confirm durable files were successfully persisted to disk storage locations
        memory_file = Path(self.test_prefix) / "memory.json"
        self.assertTrue(memory_file.exists())


if __name__ == "__main__":
    unittest.main()