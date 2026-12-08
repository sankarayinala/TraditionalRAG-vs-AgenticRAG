# Local RAG Learning Lab
## Traditional RAG vs Agentic RAG (LangChain + FAISS + Ollama)

This folder contains two fully working, local-only solutions that demonstrate the difference between classic RAG and Agentic RAG. The design follows the architecture concepts from the article *Agentic RAG, Explained and Built* (ReAct loop, reflection, stopping conditions, duplicate prevention, etc.).

Everything runs on a simple Linux VM using:
- **Ollama** for the LLM (e.g. `llama3.1:8b`)
- **FAISS** as the vector store
- **sentence-transformers** for local embeddings
- **LangChain** for the orchestration

---

### Features

Both scripts include:

- **Detailed tracing**
  - Which chunks were retrieved
  - Source file + relevance score for every chunk
  - Hop-by-hop reasoning (Agentic version)
  - Reflection decisions and stopping conditions

- **Token usage tracking**
  - Approximate token counts (via `tiktoken`) for every LLM call
  - Prompt tokens + completion tokens
  - Full summary table at the end (especially useful for comparing the cost of Traditional vs Agentic RAG)

---

### Prerequisites

- Linux VM (Ubuntu/Debian recommended)
- Python 3.10+
- Ollama installed

---

### Setup

```bash
# 1. Install Ollama and pull a model
curl -fsSL https://ollama.com/install.sh | sh
ollama pull llama3.1:8b
# Optional smaller alternative: ollama pull mistral:7b

# 2. Install Python dependencies
cd rag_solutions
pip install -r requirements.txt
```

---

### Running the Scripts

#### Traditional RAG (one-shot pipeline)
```bash
python traditional_rag.py
```
- Performs exactly one retrieval + one generation
- Shows retrieved chunks (source, distance score, text preview)
- Prints token usage for the generation call

#### Agentic RAG (ReAct + Reflection loop)
```bash
python agentic_rag.py
```
- Runs a Reason → Act → Observe → Reflect loop
- Includes query decomposition, duplicate prevention, max-hop stopping condition, and sufficiency check
- Traces every hop, retrieved chunks, and reflection decisions
- Ends with a full token usage summary across all LLM calls

---

### Recommended Test Queries

**Simple (Traditional RAG is usually sufficient):**
1. "When is cherry blossom season in Tokyo?"
2. "What is a reasonable daily budget for food in Japan?"

**Complex (Agentic RAG shows clear advantages):**
3. "I have 4 days in Japan in April, I am vegetarian, and I want to see cherry blossoms. Plan a rough itinerary and estimate the cost."
4. "What should I pack for early April in Kyoto and are there good vegetarian options near the Philosopher's Path?"
5. "Compare the best time to visit for cherry blossoms versus the cheapest time, and tell me about visa rules for US tourists."

---

### What to Observe

| Aspect                  | Traditional RAG                  | Agentic RAG                              |
|-------------------------|----------------------------------|------------------------------------------|
| Retrieval               | Single search                    | Multiple searches as needed              |
| Reasoning               | None                             | Plan → Retrieve → Reflect loop           |
| Chunk visibility        | Top-k chunks only                | All chunks across hops + duplicate filter|
| Token cost              | One LLM call                     | Multiple LLM calls (plan + reflect + answer) |
| Best for                | Direct factual questions         | Multi-part / multi-hop questions         |

Run the same complex query on both versions and compare:
- The chunks that were retrieved
- The quality/completeness of the answer
- The total token usage

---

### Files

| File                  | Description                                      |
|-----------------------|--------------------------------------------------|
| `traditional_rag.py`  | Classic one-shot RAG with tracing + token count  |
| `agentic_rag.py`      | ReAct-style agentic RAG with full loop tracing + token summary |
| `requirements.txt`    | Python dependencies                              |
| `sample_docs.txt`     | Reference copy of the sample Japan travel documents |

Sample documents are also embedded in the scripts and written to a `data/` folder on first run. FAISS indexes are built automatically.

---

Happy learning! Compare the traces and token numbers to clearly see when a simple pipeline is enough and when the agentic loop is justified.
