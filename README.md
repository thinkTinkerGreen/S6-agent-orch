
A quick demo video of the system in action:
https://youtube.com/shorts/BayrgU9lUT8?feature=share




📂 Project Directory Footprint
Plaintext
S6-agent-orch/
├── src/
│   ├── agent6.py         # Main loop application CLI & Task Orchestrator Core
│   ├── perception.py     # Perception Agent (Live gateway text mapping & validation)
│   └── decision.py       # Decision Agent (Task synthesis & response formulation)
├── state_live_run/
│   └── memory.json       # Persistent state footprint tracking logs
└── README.md             # Systems documentation & usage architecture guidelines



# Agent6 Cognitive Orchestration System (v3)

Agent6 is an advanced, multi-agent cognitive architecture built to decompose complex user prompts into structured, verifiable execution graphs. Operating over a localized high-performance LLM Gateway layer (`llm_gatewayv3`), Agent6 dynamically transitions between distinct phase states (**Perception**, **Decision**, and **Action**) across iterative loops to process multi-step tasks, manage out-of-band execution artifacts, and verify criteria alignment before delivering finalized outputs.

The system is powered natively by cloud-connected **Gemini 3.1 Flash-Lite** models, routing queries with strict Pydantic contract validation schemas over unified local socket endpoints.

---

## 🏗️ Core Architecture Overview

The system divides dynamic orchestration into a linear runtime cycle:
1. **Perception Agent (`src/perception.py`)**: Intercepts the raw user input alongside structural loop execution history. It strips code block anomalies, normalizes key signatures (e.g., mapping live model variations like `description` straight back to `text`), and outputs a clean chronological array of discrete goals.
2. **Decision & Action Substrate (`src/agent6.py` / `src/decision.py`)**: Evaluates the pending graph node, assigns active focus targets, coordinates structural data pipelines (like mock or live tool schemas such as `fetch_url`), updates persistent database histories, and binds downloaded execution fragments into dynamic memory assets.
3. **LLM Gateway (`llm_gatewayv3`)**: A multi-provider FastAPI infrastructure that loads localized configurations directly from a relative root environment scope, checks model provider maps via your authenticated `LLM_ORDER` array, and handles high-throughput token transitions.

---

## 🛠️ Prerequisites & Installation

Ensure you have Python 3.10+ installed on your host machine.

### 1. Initialize the Gateway Environment Dependencies
Navigate into your `llm_gatewayv3` directory and install the optimized networking and verification framework components:
```bash
pip install "fastapi[standard]" python-dotenv jsonschema
```

### 2. Configure Environment Secrets (`.env`)
Create an explicit `.env` file in the root folder of your **`llm_gatewayv3`** directory to map active worker endpoints and load your API keys:
```env
GEMINI_API_KEY=your_actual_gemini_api_key_here
GEMINI_MODEL=gemini-3.1-flash-lite-preview

NVIDIA_API_KEY=your_actual_nvidia_key_if_used
NVIDIA_MODEL=deepseek-ai/deepseek-v3.2

GROQ_API_KEY=your_actual_groq_key_if_used
GROQ_MODEL=llama-3.3-70b-versatile

# Define the structural order for fallback execution routing
LLM_ORDER=gemini,nvidia,groq
GATEWAY_PORT=8101
```

### 3. Initialize the Agent Orchestrator Dependencies
Switch over to your **`S6-agent-orch/`** workspace directory and ensure its virtual environment has access to high-performance async HTTP engines:
```bash
pip install httpx pydantic
```

---

## 🚀 How to Start the System

To unlock live orchestration, both the backend gateway engine and the agent interface must be run concurrently in separate terminal panels.

### Step 1: Fire Up the Backend LLM Gateway
Inside your `llm_gatewayv3` project folder, ensure any residual background socket blocks are terminated, and boot the server using your script:
```bash
# Clear any ghost background processes on port 8101
kill -9 $(lsof -t -i:8101) 2>/dev/null || true

# Boot the gateway
./run.sh
```
Verify the startup footprint logs display a clean bind configuration:
```text
INFO:     Application startup complete.
INFO:     Uvicorn running on http://0.0.0.0:8101 (Press CTRL+C to quit)
```

### Step 2: Boot the Interactive Agent Daemon Loop
Switch back to your `S6-agent-orch/` source folder and launch the continuous cognitive application engine:
```bash
PYTHONPATH=src:. python src/agent6.py
```

---

## 🖥️ How to Use the System (Interactive Walkthrough)

Once the client daemon initializes, your terminal panel lights up with an open, active command prompt. The architecture runs permanently in a listening state, spinning up isolated transactions dynamically for every query input without requiring system restarts.

### Running a Multi-Step Web Research Query
Copy and paste a dense, information-gathering query into the active `[User Prompt]` prompt box:

```text
[User Prompt] >>> Fetch https://en.wikipedia.org/wiki/Claude_Shannon and tell me his birth date, death date, and three key contributions to information theory.
```

### Understanding the Live Execution Trace Output
The system immediately calculates an un-aliased transaction scope and drives linear node execution:

```text
[Orchestrator Initialized] -> Assigned Transaction Run ID: f7ec21d3

─── iter 1 ───
[memory.read]   1 hits
[perception]    [open] Fetch the Wikipedia page for Claude Shannon    [open] Extract birth date, death date, and three contributions
[decision]      TOOL_CALL: fetch_url({"url": "https://en.wikipedia.org/wiki/Claude_Shannon"})
[action]        → [artifact art:c374a902e77e, 263065 bytes] preview: ...Claude Shannon was an American mathematician...

─── iter 2 ───
[memory.read]   2 hits
[perception]    [done] Fetch the Wikipedia page for Claude Shannon    [open] Extract birth date, death date, and three contributions attach=art:c374a902e77e
[attach]        art:c374a902e77e (263065 bytes)
[decision]      ANSWER: Claude Shannon (1916-2001) was an American mathematician...

[done] all 2 goals satisfied

===========================================================================
                        FINAL SYSTEM ANSWER                        
===========================================================================
Birth date: April 30, 1916. Death date: February 24, 2001.
Three key contributions: 
(1) 'A Mathematical Theory of Communication' (1948), establishing digital communications frameworks.
(2) Introduction of the 'bit' as a foundational information unit and the concept of entropy.
(3) The Shannon Limit, proving maximum transmission bounds over noisy channels.
===========================================================================
```

### Exiting Safely
To gracefully wind down the background execution listeners and release system resources without dumping tracking exceptions into your terminal logs, type `exit` or `quit`:
```text
[User Prompt] >>> exit
Shutting down cognitive loop safely. Goodbye!
```

---

## 📂 Project Directory Footprint

```text
S6-agent-orch/
├── src/
│   ├── agent6.py         # Main loop application CLI & Task Orchestrator Core
│   ├── perception.py     # Perception Agent (Live gateway text mapping & validation)
│   └── decision.py       # Decision Agent (Task synthesis & response formulation)
├── state_live_run/
│   └── memory.json       # Persistent state footprint tracking logs
└── README.md             # Systems documentation & usage architecture guidelines
```