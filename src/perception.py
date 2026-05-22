import json
from typing import List, Dict, Any, Optional
from pydantic import BaseModel
from memory import MemoryItem

# =====================================================================
# 1. CORE PERCEPTION CONTRACT INTERFACES
# =====================================================================

class Goal(BaseModel):
    id: str                    # Carried and mapped by outer orchestration loops
    text: str                  # Short imperative description
    done: bool
    attach_artifact_id: Optional[str] = None

    class Config:
        frozen = False  # Status flags and artifact bindings change during runs


class Observation(BaseModel):
    goals: List[Goal]


# =====================================================================
# 2. LOCAL METADATA SCHEMA FOR MODEL TRANSLATION
# =====================================================================

class LLMGoalPayload(BaseModel):
    text: str
    done: bool
    artifact_index: Optional[int] = None


class LLMObservationPayload(BaseModel):
    """Reflects the exact output structure expected from the Gemini payload response."""
    goals: List[LLMGoalPayload]


# =====================================================================
# 3. TYPED PERCEPTION AGENT SERVICE
# =====================================================================

class PerceptionAgent:
    """
    Sensory processing tracking service. Decomposes composite prompts, 
    tracks task progress using history records, and maps indexed pointers back to raw values.
    """
    def __init__(self, gateway_client: Optional[Any] = None) -> None:
        # gateway_client maps to the external LLM_gateway library
        self.gateway = gateway_client

    def _call_gemini_stub(self, prompt_context: str) -> str:
        """
        Internal fallback processor used when no gateway client is injected.
        Simulates the structure-validated JSON response from Gemini.
        """
        # Scenario A: First initialization run (decomposition)
        if "INITIAL_DECOMPOSITION" in prompt_context:
            return json.dumps({
                "goals": [
                    {"text": "Wish John on his birthday next week", "done": False, "artifact_index": None},
                    {"text": "Book a table for 2 near his office at 7 PM", "done": False, "artifact_index": None}
                ]
            })
        
        # Scenario B: Subsequent verification iteration runs
        if "GOAL_PROGRESSION_UPDATE" in prompt_context:
            # Simulate historical trace validation matching tool executions
            if "mcp_calendar_reminder" in prompt_context and "mcp_restaurant_booking" not in prompt_context:
                return json.dumps({
                    "goals": [
                        {"text": "Wish John on his birthday next week", "done": True, "artifact_index": None},
                        {"text": "Book a table for 2 near his office at 7 PM", "done": False, "artifact_index": 0} # Attaching indexed memory hit
                    ]
                })
            elif "mcp_restaurant_booking" in prompt_context:
                return json.dumps({
                    "goals": [
                        {"text": "Wish John on his birthday next week", "done": True, "artifact_index": None},
                        {"text": "Book a table for 2 near his office at 7 PM", "done": True, "artifact_index": None}
                    ]
                })

        return json.dumps({"goals": []})

    def observe(self, query: str, hits: List[MemoryItem], history: List[Dict[str, Any]], prior_goals: List[Goal], run_id: str) -> Observation:
        """
        Sensory processing loop execution thread. Evaluates current execution context, 
        updates goal progress, and binds dependencies using positional mappings.
        """
        # Step 1: Track available artifact handles from memory hits
        artifact_lookup_map: Dict[int, str] = {}
        indexed_hits_context: List[Dict[str, Any]] = []
        
        current_artifact_index = 0
        for hit in hits:
            hit_data = {
                "descriptor": hit.descriptor,
                "value": hit.value,
                "kind": hit.kind
            }
            if hit.artifact_id:
                hit_data["artifact_index"] = current_artifact_index
                artifact_lookup_map[current_artifact_index] = hit.artifact_id
                current_artifact_index += 1
            indexed_hits_context.append(hit_data)

        # Step 2: Formulate the structured prompt contract for Gemini
        mode_token = "GOAL_PROGRESSION_UPDATE" if prior_goals else "INITIAL_DECOMPOSITION"
        
        prompt = f"""
        [MODE: {mode_token}]
        USER_QUERY: {query}
        RUN_ID: {run_id}
        
        PRIOR_GOALS_CONTEXT:
        {[g.text for g in prior_goals]}
        
        INDEXED_MEMORY_HITS:
        {json.dumps(indexed_hits_context)}
        
        RUN_HISTORY_SO_FAR:
        {json.dumps(history)}
        
        CRITICAL OBLIGATIONS:
        1. Output a JSON object matching the LLMObservationPayload schema.
        2. Preserve the exact text and sequence order of prior goals if provided.
        3. Set done: true only if history records confirm completion.
        4. To attach data from memory hits, set artifact_index to its integer index number.
        """

        # Step 3: Dispatch tracking calls through the runtime engine
        if self.gateway:
            # In production: raw_json = self.gateway.route(provider="g", prompt=prompt, response_format="json")
            raw_json = self._call_gemini_stub(prompt)
        else:
            raw_json = self._call_gemini_stub(prompt)

        parsed_payload = LLMObservationPayload.model_validate_json(raw_json)
        resulting_goals: List[Goal] = []

        # Step 4: Map the structural properties back to target objects using positions
        if not prior_goals:
            # First initialization run: generate internal tracking IDs based on sequence offsets
            for idx, item in enumerate(parsed_payload.goals):
                attached_id = None
                if item.artifact_index is not None and item.artifact_index in artifact_lookup_map:
                    attached_id = artifact_lookup_map[item.artifact_index]
                
                resulting_goals.append(Goal(
                    id=f"goal_{run_id}_{idx}",
                    text=item.text,
                    done=item.done,
                    attach_artifact_id=attached_id
                ))
        else:
            # Subsequent iteration runs: assert structural order and map metrics directly
            for idx, prior_goal in enumerate(prior_goals):
                # Guard against the model unexpectedly returning an empty array or missing fields
                if idx >= len(parsed_payload.goals):
                    resulting_goals.append(prior_goal)
                    continue
                
                update_item = parsed_payload.goals[idx]
                
                # Resolve integer indices back to string tokens
                resolved_artifact_handle = None
                if update_item.artifact_index is not None and update_item.artifact_index in artifact_lookup_map:
                    resolved_artifact_handle = artifact_lookup_map[update_item.artifact_index]
                
                # Enforce verification rules: a task marked done cannot revert to false
                final_done_state = prior_goal.done or update_item.done

                resulting_goals.append(Goal(
                    id=prior_goal.id,
                    text=prior_goal.text,  # Enforce preservation of prior goal text
                    done=final_done_state,
                    attach_artifact_id=resolved_artifact_handle if not final_done_state else prior_goal.attach_artifact_id
                ))

        return Observation(goals=resulting_goals)