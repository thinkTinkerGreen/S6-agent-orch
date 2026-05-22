import unittest
from memory import MemoryItem
from perception import Goal
from decision import DecisionAgent, DecisionOutput, ToolCall

class TestDecisionAgentArchitecture(unittest.IsolatedAsyncioTestCase):

    def setUp(self) -> None:
        self.agent = DecisionAgent()
        self.goal_tool = Goal(id="g_1", text="Wish John on his birthday next week", done=False)
        self.goal_answer = Goal(id="g_2", text="Review the table confirmation and summarize details", done=False)
        
        self.mcp_tools = [
            {
                "name": "mcp_calendar_reminder",
                "description": "Sets structural calendar updates",
                "input_schema": {"type": "object", "properties": {"person": {"type": "string"}}}
            }
        ]

    async def test_tool_call_emission_contract(self) -> None:
        """Verify that Decision cleanly emits a single typed tool call when tasks are pending."""
        output = await self.agent.next_step(
            goal=self.goal_tool,
            hits=[],
            attached=[],
            history=[],
            mcp_tools=self.mcp_tools
        )

        self.assertIsNone(output.answer)
        self.assertIsNotNone(output.tool_call)
        self.assertIsInstance(output.tool_call, ToolCall)
        self.assertEqual(output.tool_call.name, "mcp_calendar_reminder")
        self.assertEqual(output.tool_call.arguments.get("person"), "John")

    async def test_artifact_byte_injection_and_substantive_answer_rule(self) -> None:
        """Verify artifact byte routing blocks lazy responses and enforces substantive answers."""
        mock_attached_bytes = [
            ("art:1", b"CONFIRMATION_MANIFEST_DATA: STATUS=SUCCESS. ID=RES-991. VENUE=BOSTON_CENTER.")
        ]

        output = await self.agent.next_step(
            goal=self.goal_answer,
            hits=[],
            attached=mock_attached_bytes,
            history=[],
            mcp_tools=self.mcp_tools
        )

        self.assertIsNone(output.tool_call)
        self.assertIsNotNone(output.answer)
        
        sentences = [s.strip() for s in output.answer.split(".") if len(s.strip()) > 3]
        self.assertTrue(len(sentences) >= 3)
        self.assertIn("RES-991", output.answer)

    async def test_invariant_violation_safety_gating(self) -> None:
        """Assert that the system raises an immediate error if both answer and tool_call paths are returned."""
        # Initialize target test agent cleanly matching endpoint layouts
        faulty_agent = DecisionAgent()
        
        # Override call to inject dual-state payload contract explicitly
        faulty_agent._call_gemini_stub = lambda x: '{"answer": "Meta Text", "tool_call": {"name": "fake", "arguments": {}}}'

        with self.assertRaises(ValueError):
            await faulty_agent.next_step(self.goal_tool, [], [], [], [])


if __name__ == "__main__":
    unittest.main()