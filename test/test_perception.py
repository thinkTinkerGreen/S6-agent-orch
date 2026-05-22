import unittest
from datetime import datetime, timezone
from memory import MemoryItem
from perception import PerceptionAgent, Goal

class TestPerceptionAgentArchitecture(unittest.TestCase):

    def setUp(self) -> None:
        self.agent = PerceptionAgent()
        self.run_id = "test_run_9912"
        self.query = "Hey assistant, remind me to wish John on his birthday next week and also book a table for 2 near his office at 7 PM."
        
        # Seed memory hit with a large document reference identifier token
        self.mock_hits = [
            MemoryItem(
                id="mem_fact_01",
                kind="fact",
                keywords=["john", "office", "profile"],
                descriptor="John's Primary Office Address Map Grid Location Document",
                value={"address": "100 Innovation Way, Boston"},
                artifact_id="art:77fa8211b302",  # Global cryptographic token reference key
                source="crm_db",
                run_id="global_init",
                confidence=1.0,
                created_at=datetime.now(timezone.utc)
            )
        ]

    def test_obligation_1_initial_decomposition(self) -> None:
        """Obligation 1: Verify raw query translates to flat imperative statements when prior goals are empty."""
        observation = self.agent.observe(
            query=self.query,
            hits=self.mock_hits,
            history=[],
            prior_goals=[],
            run_id=self.run_id
        )

        self.assertEqual(len(observation.goals), 2)
        self.assertEqual(observation.goals[0].text, "Wish John on his birthday next week")
        self.assertEqual(observation.goals[0].done, False)
        self.assertTrue(observation.goals[0].id.startswith(f"goal_{self.run_id}"))

    def test_obligation_2_and_3_progress_verification_and_artifact_mapping(self) -> None:
        """Obligation 2 & 3: Read execution logs, map completion flags, and resolve integer index pointers back to real assets."""
        # 1. Generate primary goals sequence vector
        initial_obs = self.agent.observe(self.query, self.mock_hits, [], [], self.run_id)
        prior_goals = initial_obs.goals

        # 2. Simulate historical change event logs
        simulated_history = [
            {"action": "mcp_calendar_reminder", "arguments": {"person": "John"}, "status": "SUCCESS"}
        ]

        # 3. Fire subsequent iteration verification run
        updated_obs = self.agent.observe(
            query=self.query,
            hits=self.mock_hits,
            history=simulated_history,
            prior_goals=prior_goals,
            run_id=self.run_id
        )

        # Check completed status mapping conditions
        self.assertTrue(updated_obs.goals[0].done)  # First task is resolved
        self.assertFalse(updated_obs.goals[1].done) # Second task remains open
        
        # Confirm integer index '0' translated back to the string key format 'art:...'
        self.assertEqual(updated_obs.goals[1].attach_artifact_id, "art:77fa8211b302")

    def test_obligation_4_positional_identity_preservation(self) -> None:
        """Obligation 4: Assert structural sequence invariants—ordering must remain stable across iteration runs."""
        initial_obs = self.agent.observe(self.query, self.mock_hits, [], [], self.run_id)
        prior_goals = initial_obs.goals
        prior_ids = [g.id for g in prior_goals]

        simulated_history = [
            {"action": "mcp_calendar_reminder", "arguments": {"person": "John"}, "status": "SUCCESS"}
        ]

        updated_obs = self.agent.observe(
            query=self.query,
            hits=self.mock_hits,
            history=simulated_history,
            prior_goals=prior_goals,
            run_id=self.run_id
        )
        updated_ids = [g.id for g in updated_obs.goals]

        # Assert sequence tracking layouts didn't shift positions
        self.assertEqual(prior_ids, updated_ids)
        self.assertEqual(updated_obs.goals[0].text, prior_goals[0].text)
        self.assertEqual(updated_obs.goals[1].text, prior_goals[1].text)


if __name__ == "__main__":
    unittest.main()