import unittest
from memory import MemoryItem
from perception import Goal
from decision import DecisionAgent, DecisionOutput, ToolCall

class TestDecisionAgentArchitecture(unittest.TestCase):

    def setUp(self) -> None:
        self.agent = DecisionAgent()
        self.goal_tool = Goal(id="g_1", text="Wish John on his birthday next week", done=False)
        self.goal_answer = Goal(id="g_2", text="Review the table confirmation and summarize details", done=False)
        
        # Define available platform MCP tool signatures
        self.mcp_tools = [
            {
                "name": "mcp_calendar_reminder",
                "description": "Sets structural calendar updates",
                "input_schema": {"type": "object", "properties": {"person": {"type": "string"}}}
            }
        ]

    def test_tool_call_emission_contract(self) -> None:
        """Verify that Decision cleanly emits a single typed tool call when tasks are pending."""
        output = self.agent.next_step(
            goal=self.goal_tool,
            hits=[],
            attached=[],
            history=[],
            mcp_tools=self.mcp_tools
        )

        self.assertNil = self.assertIsNone
        self.assertIsNone(output.answer)
        self.assertIsNotNone(output.tool_call)
        self.assertIsInstance(output.tool_call, ToolCall)
        self.assertEqual(output.tool_call.name, "mcp_calendar_reminder")
        self.assertEqual(output.tool_call.arguments.get("person"), "John")

    def test_artifact_byte_injection_and_substantive_answer_rule(self) -> None:
        """Verify artifact byte routing blocks lazy responses and enforces substantive answers."""
        # Simulate passing raw byte buffers extracted from the out-of-band store
        mock_attached_bytes = [
            ("art:1", b"CONFIRMATION_MANIFEST_DATA: STATUS=SUCCESS. ID=RES-991. VENUE=BOSTON_CENTER.")
        ]

        output = self.agent.next_step(
            goal=self.goal_answer,
            hits=[],
            attached=mock_attached_bytes,
            history=[],
            mcp_tools=self.mcp_tools
        )

        self.assertIsNone(output.tool_call)
        self.assertIsNotNone(output.answer)
        
        # Verify substantive output length criteria (3+ sentences or structural lists)
        sentences = [s.strip() for s in output.answer.split(".") if len(s.strip()) > 3]
        self.assertTrue(len(sentences) >= 3)
        self.assertIn("RES-991", output.answer)

    def test_invariant_violation_safety_gating(self) -> None:
        """Assert that the system raises an immediate error if both answer and tool_call paths are returned."""
        class MaliciousGatewayStub:
            def route(self, *args, **kwargs):
                return '{"answer": "Meta text", "tool_call": {"name": "fake_tool", "arguments": {}}}'

        faulty_agent = DecisionAgent(gateway_client=MaliciousGatewayStub())
        # Force code error processing checks by mocking an invalid dual response
        faulty_agent._call_gemini_stub = lambda x: '{"answer": "Meta Text", "tool_call": {"name": "fake", "arguments": {}}}'

        with self.assertRaises(ValueError):
            faulty_agent.next_step(self.goal_tool, [], [], [], [])


if __name__ == "__main__":
    unittest.main()