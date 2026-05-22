import unittest
import shutil
from pathlib import Path
from artifact import ArtifactStore
from decision import ToolCall
from action import ActionAgent, ContentBlock, McpResult

# =====================================================================
# 3. ASYNC MOCK PLATFORM STUBS
# =====================================================================

class MockMcpSessionStub:
    """Simulates a live connection handle running target tool responses."""
    def __init__(self, simulation_mode: str) -> None:
        self.mode = simulation_mode

    async def call_tool(self, name: str, arguments: dict) -> McpResult:
        if self.mode == "lean":
            return McpResult(content=[ContentBlock(type="text", text="SUCCESS: Time trace is 12:00 PM.")])
        elif self.mode == "oversized":
            # Return a massive text payload to trigger the 4 KB splitting valve
            large_text = "SCRAPED_DATA_LINE_STREAM_BUFF_MARKER\n" * 200
            return McpResult(content=[ContentBlock(type="text", text=large_text)])
        raise ValueError("Invalid testing mode target state config.")


# =====================================================================
# 4. TRANSACTIONS SUITE TEST WORKER
# =====================================================================

class TestActionAgentArchitecture(unittest.IsolatedAsyncioTestCase):

    def setUp(self) -> None:
        """Isolate staging environment footprints before running each test case."""
        self.test_dir = Path("state_test_action")
        self.store = ArtifactStore(storage_dir=str(self.test_dir))
        # Hardcode threshold to 4096 bytes matching Session 6 specification guidelines
        self.agent = ActionAgent(artifact_store=self.store, threshold_bytes=4096)

    def tearDown(self) -> None:
        """Clean temporary test storage tracking spaces completely post-run."""
        if self.test_dir.exists():
            shutil.rmtree(self.test_dir)

    async def test_behavior_1_leak_blockade(self) -> None:
        """Behavior 1: Confirm that passing an internal 'art:X' handle causes an instant safe refusal."""
        malicious_call = ToolCall(
            name="read_file",
            arguments={"path": "art:1"}  # Accidental leak passing a handle as a real path parameter
        )
        
        session = MockMcpSessionStub(simulation_mode="lean")
        descriptor, artifact_id = await self.agent.execute(session, malicious_call)
        
        self.assertIsNone(artifact_id)
        self.assertIn("CRITICAL DISPATCH ERROR", descriptor)
        self.assertIn("Artifact handles are tracking addresses", descriptor)

    async def test_behavior_2_lean_direct_passthrough(self) -> None:
        """Behavior 2: Confirm that small payload returns pass straight through with no artifact generation."""
        valid_call = ToolCall(
            name="get_time",
            arguments={}
        )
        
        session = MockMcpSessionStub(simulation_mode="lean")
        descriptor, artifact_id = await self.agent.execute(session, valid_call)
        
        self.assertIsNone(artifact_id)
        self.assertEqual(descriptor, "SUCCESS: Time trace is 12:00 PM.")

    async def test_behavior_3_oversized_payload_shunting(self) -> None:
        """Behavior 3: Confirm that payloads crossing 4 KB auto-shunt to storage, generating an 'art:1' handle token."""
        valid_call = ToolCall(
            name="fetch_url",
            arguments={"url": "https://example.com/huge_dataset.csv"}
        )
        
        session = MockMcpSessionStub(simulation_mode="oversized")
        descriptor, artifact_id = await self.agent.execute(session, valid_call)
        
        # Verify handle string token matches formatting expectations
        self.assertEqual(artifact_id, "art:1")
        self.assertTrue(self.store.exists(1))
        
        # Assert the formatted context tracking window descriptor string structure matches
        self.assertTrue(descriptor.startswith("[artifact art:1,"))
        self.assertIn("bytes] preview:", descriptor)
        
        # Verify content integrity is perfectly preserved out-of-band
        persisted_bytes = self.store.get_bytes(1)
        self.assertTrue(len(persisted_bytes) > 4096)
        self.assertTrue(persisted_bytes.startswith(b"SCRAPED_DATA_LINE_STREAM_BUFF_MARKER"))


if __name__ == "__main__":
    unittest.main()