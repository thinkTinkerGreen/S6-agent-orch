import os
import shutil
import unittest
from pathlib import Path
from artifact import ArtifactStore
from memory import MemoryAgent
from memory import MemoryItem

class TestStorageCoreArchitecture(unittest.TestCase):
    
    def setUp(self) -> None:
        """Isolate staging environment footprints before running each test case."""
        self.test_dir = Path("state_test")
        self.artifact_dir = self.test_dir / "artifacts"
        self.memory_file = self.test_dir / "memory.json"
        
        # Clean down residual histories
        if self.test_dir.exists():
            shutil.rmtree(self.test_dir)
            
        self.store = ArtifactStore(storage_dir=str(self.artifact_dir))
        self.memory = MemoryAgent(storage_path=str(self.memory_file))

    def tearDown(self) -> None:
        """Clean temporary test storage tracking spaces completely post-run."""
        if self.test_dir.exists():
            shutil.rmtree(self.test_dir)

    # =====================================================================
    # ARTIFACT STORE ENGINE TESTING
    # =====================================================================
    
    def test_artifact_lifecycle_and_file_isolation(self) -> None:
        """Assert that files write into isolated .bin and .json pairs on disk."""
        payload = b"<html><body>Massive Restaurant Menu Blueprint Dump ...</body></html>"
        
        handle = self.store.put(
            payload,
            content_type="text/html",
            source="mcp_web_fetcher",
            descriptor="Scraped menu information text payload matching location criteria"
        )
        
        # Validate return handle format matches operational standard
        self.assertEqual(handle, "art:1")
        self.assertTrue(self.store.exists(1))
        
        # Verify file presence on local storage paths
        bin_file = self.artifact_dir / "1.bin"
        json_file = self.artifact_dir / "1.json"
        
        self.assertTrue(bin_file.exists())
        self.assertTrue(json_file.exists())
        
        # Confirm file bytes reading correctness
        self.assertEqual(self.store.get_bytes(1), payload)
        
        # Confirm meta configurations parsing correctly
        meta = self.store.get_meta(1)
        self.assertEqual(meta.id, 1)
        self.assertEqual(meta.content_type, "text/html")
        self.assertEqual(meta.size_bytes, len(payload))

    def test_artifact_content_deduplication(self) -> None:
        """Verify identical payloads resolve to the same ID instead of multiplying."""
        payload = b"DUMMY_WEB_PAGE_RAW_BYTES_STREAM"
        
        handle_one = self.store.put(payload, content_type="text/plain", source="src", descriptor="desc")
        handle_two = self.store.put(payload, content_type="text/plain", source="src", descriptor="desc")
        
        # Verify handle IDs point to matching entries
        self.assertEqual(handle_one, "art:1")
        self.assertEqual(handle_two, "art:1")
        
        # Verify file count on disk stays at one pair
        files = list(self.artifact_dir.glob("*"))
        # Accounts for 1.bin, 1.json, and manifest.json
        self.assertEqual(len(files), 3)

    # =====================================================================
    # MEMORY AGENT INFRASTRUCTURE TESTING
    # =====================================================================

    def test_memory_ingestion_and_lexical_overlap_reads(self) -> None:
        """Confirm token keyword matching calculations run correctly without using any tokens."""
        run_id = "run_session_001"
        
        # Record facts via LLM-assisted classification loops
        self.memory.remember("Wish John on his birthday next week", "user", run_id, "G-1")
        self.memory.remember("Book a table near his office", "user", run_id, "G-2")
        
        # Query keyword retrieval checks matching intersections
        hits = self.memory.read(query="John's birthday calendar records")
        
        self.assertTrue(len(hits) >= 1)

        # Assert that the returned object is an absolute, valid instance of MemoryItem
        self.assertIsInstance(hits[0], MemoryItem)
        self.assertEqual(hits[0].kind, "fact")
        self.assertEqual(hits[0].value.get("name"), "John")
        self.assertIn("john", hits[0].keywords)

    def test_zero_cost_tool_outcome_recording_with_handles(self) -> None:
        """Confirm tool outcome records capture artifact tracking keys correctly."""
        run_id = "run_session_001"
        
        # Log programmatic dispatches directly into tracking indexes
        outcome = self.memory.record_outcome(
            tool_name="mcp_restaurant_service",
            arguments={"covers": 2, "time": "19:00"},
            result_text="SUCCESS: Confirmed table",
            artifact_id="art:1",
            run_id=run_id,
            goal_id="G-2"
        )
        
        # Confirm outcome values mapping attributes perfectly
        self.assertEqual(outcome.kind, "tool_outcome")
        self.assertEqual(outcome.artifact_id, "art:1")
        self.assertIn("mcp_restaurant_service", outcome.keywords)
        
        # Verify database reload persistence consistency
        reloaded_memory = MemoryAgent(storage_path=str(self.memory_file))
        filtered_hits = reloaded_memory.filter(kinds=["tool_outcome"])
        
        self.assertEqual(len(filtered_hits), 1)
        self.assertEqual(filtered_hits[0].artifact_id, "art:1")


if __name__ == "__main__":
    print("Executing structural validation test suite across system components...")
    unittest.main()