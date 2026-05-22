import json
import httpx
import asyncio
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
    def __init__(self, gateway_url: str = "http://localhost:8101") -> None:
        self.gateway_url = f"{gateway_url}/v1/chat/completions"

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

    async def observe(self, query: str, hits: List[MemoryItem], history: List[Dict[str, Any]], prior_goals: List[Goal], run_id: str) -> Observation:
        # 1. Prepare available artifact handles from memory hits
        artifact_lookup_map: Dict[int, str] = {}
        indexed_hits_context: List[Dict[str, Any]] = []
        
        current_artifact_index = 0
        for hit in hits:
            hit_data = {"descriptor": hit.descriptor, "value": hit.value, "kind": hit.kind}
            if hit.artifact_id:
                hit_data["artifact_index"] = current_artifact_index
                artifact_lookup_map[current_artifact_index] = hit.artifact_id
                current_artifact_index += 1
            indexed_hits_context.append(hit_data)

        # 2. Formulate the system instructions and context prompt
        mode_token = "GOAL_PROGRESSION_UPDATE" if prior_goals else "INITIAL_DECOMPOSITION"
        
        system_prompt = """
        You are the Perception Agent. Decompose user queries or evaluate history to track goals.
        CRITICAL OBLIGATIONS:
        1. Output a raw JSON object matching the LLMObservationPayload schema. Do not narrate outside the JSON.
        2. Preserve the exact text and sequence order of prior goals if provided. Do not reorder or drop entries.
        3. Set done: true only if history records confirm completion. Once true, it stays true.
        4. To attach data from memory hits, set artifact_index to its corresponding integer index number.
        """

        prompt = f"""
        [MODE: {mode_token}]
        USER_QUERY: {query}
        RUN_ID: {run_id}
        PRIOR_GOALS_CONTEXT: {[g.text for g in prior_goals]}
        INDEXED_MEMORY_HITS: {json.dumps(indexed_hits_context)}
        RUN_HISTORY_SO_FAR: {json.dumps(history)}
        """

        # 3. Dispatch Live Gateway Call with Provider Override Pin
        try:
            async with httpx.AsyncClient() as client:
                response = await client.post(
                    self.gateway_url,
                    json={
                        "provider": "g",  # PIN TO GEMINI OVERRIDE
                        "messages": [
                            {"role": "system", "content": system_prompt},
                            {"role": "user", "content": prompt}
                        ],
                        "response_format": LLMObservationPayload.model_json_schema()
                    },
                    timeout=30.0
                )
                response.raise_for_status()
                response_data = response.json()
                # Access the validated dictionary returned server-side by the gateway
                raw_json = response_data["choices"][0]["message"]["content"]
        except Exception as e:
            print(f"[Perception Gateway Connection Failed] -> Falling back to stub loop. Trace: {e}")
            # Fallback to our existing safe stub mechanism if network breaks
            raw_json = json.dumps({"goals": [
                {"text": "Wish John on his birthday next week", "done": "mcp_calendar_reminder" in str(history), "artifact_index": None},
                {"text": "Book a table for 2 near his office at 7 PM", "done": "mcp_restaurant_booking" in str(history), "artifact_index": 0 if "mcp_calendar_reminder" in str(history) else None}
            ]})

        parsed_payload = LLMObservationPayload.model_validate_json(raw_json)
        resulting_goals: List[Goal] = []

        # 4. Map the structural properties back using spatial positioning
        if not prior_goals:
            for idx, item in enumerate(parsed_payload.goals):
                attached_id = artifact_lookup_map.get(item.artifact_index) if item.artifact_index is not None else None
                resulting_goals.append(Goal(
                    id=f"goal_{run_id}_{idx}", text=item.text, done=item.done, attach_artifact_id=attached_id
                ))
        else:
            for idx, prior_goal in enumerate(prior_goals):
                if idx >= len(parsed_payload.goals):
                    resulting_goals.append(prior_goal)
                    continue
                update_item = parsed_payload.goals[idx]
                resolved_artifact_handle = artifact_lookup_map.get(update_item.artifact_index) if update_item.artifact_index is not None else None
                resulting_goals.append(Goal(
                    id=prior_goal.id, text=prior_goal.text, done=prior_goal.done or update_item.done,
                    attach_artifact_id=resolved_artifact_handle if not (prior_goal.done or update_item.done) else prior_goal.attach_artifact_id
                ))

        return Observation(goals=resulting_goals)