# Local RAG Learning Lab
## Traditional RAG vs Agentic RAG (LangChain + FAISS + Ollama)

This folder contains two fully working local solutions that demonstrate the difference between classic RAG and Agentic RAG, based on the architecture concepts from "Agentic RAG, Explained and Built".

**Both scripts now include detailed tracing** so you can see:
- Which chunks were retrieved
- Sources and relevance scores
- Hop-by-hop reasoning (in the agentic version)
- Reflection decisions and stopping conditions

### Prerequisites
- Linux VM (Ubuntu/Debian recommended)
- Python 3.10+
- Ollama installed

### 1. Install Ollama
```bash
curl -fsSL https://ollama.com/install.sh | sh
ollama pull llama3.1:8b
# Optional smaller alternative: ollama pull mistral:7b
```

### 2. Install Python dependencies
```bash
cd rag_solutions
pip install -r requirements.txt
```

### 3. Run Traditional RAG (one-shot with tracing)
```bash
python traditional_rag.py
```
- Builds a FAISS index on first run
- Does exactly one retrieval + one generation
- **Traces** the top-k chunks (source, distance score, text preview) before answering

### 4. Run Agentic RAG (ReAct loop with tracing)
```bash
python agentic_rag.py
```
- Uses the same documents
- Runs a Reason → Act → Observe → Reflect loop
- Includes: query decomposition, duplicate prevention (`seen_ids`), max hop stopping condition, and a sufficiency check
- **Traces** each hop, retrieved chunks with scores, reflection results, and a final summary of all context used

### Recommended Test Queries

**Simple (Traditional RAG is enough):**
1. "When is cherry blossom season in Tokyo?"
2. "What is a reasonable daily budget for food in Japan?"

**Complex (Agentic RAG shines):**
3. "I have 4 days in Japan in April, I am vegetarian, and I want to see cherry blossoms. Plan a rough itinerary and estimate the cost."
4. "What should I pack for early April in Kyoto and are there good vegetarian options near the Philosopher's Path?"
5. "Compare the best time to visit for cherry blossoms versus the cheapest time, and tell me about visa rules for US tourists."

### Key Differences to Observe (with Tracing)
- Traditional RAG always does one search. The trace shows exactly which chunks it used.
- Agentic RAG decomposes the question, searches again if needed, and stops with a hard hop limit. The trace shows the full reasoning loop and every chunk considered.
- Compare the retrieved chunks between the two for the same complex query to see where the agentic version gathers more relevant context.

### Files
- `traditional_rag.py` — Classic pipeline with chunk tracing
- `agentic_rag.py` — ReAct-style agentic version with hop-by-hop tracing
- `requirements.txt`
- Sample documents are embedded in the scripts (written to `data/` on first run)

Happy learning!
