# Local RAG Learning Lab
## Traditional RAG vs Agentic RAG (LangChain + FAISS + Ollama)

This folder contains two fully working local solutions that demonstrate the difference between classic RAG and Agentic RAG, based on the architecture concepts from "Agentic RAG, Explained and Built".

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

### 3. Run Traditional RAG (one-shot)
```bash
python traditional_rag.py
```
- Builds a FAISS index on first run
- Does exactly one retrieval + one generation
- Fast and predictable

### 4. Run Agentic RAG (ReAct loop)
```bash
python agentic_rag.py
```
- Uses the same documents
- Runs a Reason → Act → Observe → Reflect loop
- Includes: query decomposition, duplicate prevention (`seen_ids`), max hop stopping condition, and a sufficiency check
- Slower but handles multi-part questions better

### Recommended Test Queries

**Simple (Traditional RAG is enough):**
1. "When is cherry blossom season in Tokyo?"
2. "What is a reasonable daily budget for food in Japan?"

**Complex (Agentic RAG shines):**
3. "I have 4 days in Japan in April, I am vegetarian, and I want to see cherry blossoms. Plan a rough itinerary and estimate the cost."
4. "What should I pack for early April in Kyoto and are there good vegetarian options near the Philosopher's Path?"
5. "Compare the best time to visit for cherry blossoms versus the cheapest time, and tell me about visa rules for US tourists."

### Key Differences to Observe
- Traditional RAG always does one search. It often misses secondary facts.
- Agentic RAG decomposes the question, searches again if needed, and stops with a hard hop limit.
- Watch the console output in the agentic version to see the loop, reflection, and stopping conditions.

### Files
- `traditional_rag.py` — Classic pipeline
- `agentic_rag.py` — ReAct-style agentic version
- `requirements.txt`
- Sample documents are embedded in the scripts (written to `data/` on first run)

Happy learning!
