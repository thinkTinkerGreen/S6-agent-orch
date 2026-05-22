import uuid
import asyncio
from typing import List, Dict, Any, Optional
from pydantic import BaseModel

# Import our typed service layers
from artifact import ArtifactStore
from memory import MemoryAgent, MemoryItem
from perception import PerceptionAgent, Goal, Observation
from decision import DecisionAgent, DecisionOutput, ToolCall
from action import ActionAgent

# =====================================================================
# 1. CORE SYSTEM INITIALIZATION & CONTEXT MANAGERS
# =====================================================================

class FakeMcpSession:
    """Mock interface mirroring an async connection to mcp_server.py."""
    async def call_tool(self, name: str, arguments: dict) -> Dict[str, Any]:
        # Emulating successful tool executions for the orchestrator loop
        if name == "mcp_calendar_reminder":
            return {"content": [{"type": "text", "text": "SUCCESS: Reminder registered."}]}
        elif name == "mcp_restaurant_booking":
            return {"content": [{"type": "text", "text": "SUCCESS: Table reserved. Handle: RES-991."}]}
        return {"content": [{"type": "text", "text": "SUCCESS: Operation complete."}]}

    async def __aenter__(self):
        return self

    async def __aexit__(self, exc_type, exc_val, exc_tb):
        pass


# =====================================================================
# 2. THE MAIN COGNITIVE ENGINE LOOP
# =====================================================================

class Agent6Orchestrator:
    """
    The main orchestrator loop coordinating the 5-Agent Cognitive System.
    Maintains run history, tracks goal states, and manages artifact data boundaries.
    """
    def __init__(self, storage_prefix: str = "state") -> None:
        self.artifacts = ArtifactStore(storage_dir=f"{storage_prefix}/artifacts")
        self.memory = MemoryAgent(storage_path=f"{storage_prefix}/memory.json")
        self.perception = PerceptionAgent()
        self.decision = DecisionAgent()
        self.action = ActionAgent(artifact_store=self.artifacts)
        self.max_iterations = 5

    def final_answer_from(self, history: List[Dict[str, Any]]) -> str:
        """Extracts the final substantive conclusion string from history events."""
        answers = [h["text"] for h in history if h["kind"] == "answer"]
        if answers:
            return answers[-1]
        return "Task complete. The requested process executed successfully across all target domains."

    async def run(self, query: str) -> str:
        run_id = uuid.uuid4().hex[:8]
        history: List[Dict[str, Any]] = []
        prior_goals: List[Goal] = []

        print(f"\n[Orchestrator Initialized] -> Assigned Transaction Run ID: {run_id}")

        # 1. Durable memory contract: record user text on initialization
        self.memory.remember(query, source="user_query", run_id=run_id)

        # 2. Boot up communication channels to tools
        async with FakeMcpSession() as session:
            # Simulated tool mapping list provided to Decision Agent
            mcp_tools = [
                {"name": "mcp_calendar_reminder", "description": "Sets structural calendar updates"},
                {"name": "mcp_restaurant_booking", "description": "Reserves vendor table spaces"}
            ]

            # 3. Core Processing Loop Step
            for it in range(1, self.max_iterations + 1):
                print(f"\n--- [AGENT6 LOOP ITERATION {it}] ---")
                
                # Step A: Query memory hits without dragging in large artifact payloads
                hits = self.memory.read(query, history=str(history))
                
                # Step B: Pass context down to Perception for goal tracking and updates
                obs = await self.perception.observe(query, hits, history, prior_goals, run_id)
                prior_goals = obs.goals
                
                # Verify structural completion conditions
                all_done = all(g.done for g in prior_goals)
                if all_done and len(prior_goals) > 0:
                    print(f"[Orchestrator] -> All perception goals evaluate to 'done'. Breaking loop.")
                    break

                # Step C: Select the next open target goal in the sequence
                unfinished_goals = [g for g in prior_goals if not g.done]
                if not unfinished_goals:
                    break
                goal = unfinished_goals[0]
                
                print(f"[Active Goal Focus] -> Targeting ID: {goal.id} | Context: '{goal.text}'")

                # Step D: Pull raw bytes from artifact store ONLY if Perception sets attach_artifact_id
                attached = []
                if goal.attach_artifact_id:
                    if self.artifacts.exists(int(goal.attach_artifact_id.split(":")[-1])):
                        print(f"  [Artifact Boundary Engine] -> Attacking raw byte payload for handle: {goal.attach_artifact_id}")
                        art_id_int = int(goal.attach_artifact_id.split(":")[-1])
                        attached.append((
                            goal.attach_artifact_id,
                            self.artifacts.get_bytes(art_id_int)
                        ))
                    else:
                        print(f"  [Artifact Guard Exception] -> Token handle '{goal.attach_artifact_id}' not found on disk. Dropping handle.")

                # Step E: Query Decision Agent for the next step execution route
                out = await self.decision.next_step(goal, hits, attached, history, mcp_tools)

                # Step F: Evaluate branch returns
                if out.answer:
                    print(f"  [Decision Agent Emission] -> Substantive answer text returned.")
                    history.append({
                        "iter": it, "kind": "answer",
                        "goal_id": goal.id, "text": out.answer
                    })
                    continue

                if out.tool_call:
                    print(f"  [Decision Agent Emission] -> Tool call signature requested: '{out.tool_call.name}'")
                    
                    # Step G: Execute tool call and record the results
                    result_text, art_id = await self.action.execute(session, out.tool_call)
                    
                    # Log the output in history and persist it to long-term memory
                    self.memory.record_outcome(
                        tool_name=out.tool_call.name,
                        arguments=out.tool_call.arguments,
                        result_text=result_text,
                        artifact_id=art_id,
                        run_id=run_id,
                        goal_id=goal.id
                    )
                    
                    history.append({
                        "iter": it, "kind": "action",
                        "goal_id": goal.id, "tool": out.tool_call.name,
                        "arguments": out.tool_call.arguments,
                        "result_descriptor": result_text[:300],
                        "artifact_id": art_id
                    })

        return self.final_answer_from(history)