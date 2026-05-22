import asyncio
import os
import shutil
from pathlib import Path
from agent6 import Agent6Orchestrator

async def main():
    # 1. Setup a clean sandbox storage space for this manual live run
    run_storage = "state_live_run"
    if os.path.exists(run_storage):
        shutil.rmtree(run_storage)
        
    print("=" * 70)
    print("        BOOTING AGENT6 COGNITIVE ORCHESTRATION SYSTEM          ")
    print("=" * 70)
    
    # 2. Instantiate the orchestrator sitting on our clean live run path
    orchestrator = Agent6Orchestrator(storage_prefix=run_storage)
    
    # 3. Define your test prompt
    test_prompt = (
        "Hey assistant, remind me to wish John on his birthday next week "
        "and also book a table for 2 near his office at 7 PM."
    )
    
    print(f"\n[User Input Prompt]:\n>>> \"{test_prompt}\"")
    
    # 4. Fire the engine loop
    try:
        final_answer = await orchestrator.run(test_prompt)
        
        print("\n" + "=" * 70)
        print("                        FINAL SYSTEM ANSWER                    ")
        print("=" * 70)
        print(f"\n{final_answer}\n")
        
    except Exception as e:
        print(f"\n[Execution Exception]: {str(e)}")
        
    # 5. Inspect the disk footprint to see the decoupling in action
    print("=" * 70)
    print("                 STATE DATABASE INSPECTION FOOTPRINT           ")
    print("=" * 70)
    memory_json = Path(run_storage) / "memory.json"
    artifact_dir = Path(run_storage) / "artifacts"
    
    if memory_json.exists():
        with open(memory_json, "r") as f:
            log_count = f.read().count('"id":')
        print(f" -> Durable Memory Index: Cleanly tracked {log_count} state entries inside {memory_json}")
    
    if artifact_dir.exists():
        artifact_files = list(artifact_dir.glob("*"))
        print(f" -> Out-of-Band Artifact Store: Managed {len(artifact_files)} files under {artifact_dir}/")
    print("=" * 70)

if __name__ == "__main__":
    asyncio.run(main())