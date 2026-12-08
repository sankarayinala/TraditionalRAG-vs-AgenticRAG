"""
Agentic RAG (ReAct-style loop) with Tracing
===========================================
Reason → Act → Observe → Reflect, with stopping conditions and duplicate prevention.
Shows full chunk details, hop-by-hop reasoning, and all context used for the final answer.

Setup:
1. Same as traditional_rag.py (Ollama + requirements)
2. python agentic_rag.py
"""

import os
from pathlib import Path
from typing import List, Dict, Any
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
import tiktoken

# ---------------------------------------------------------------------------
# Token counting helper
# ---------------------------------------------------------------------------
def count_tokens(text: str, model: str = "cl100k_base") -> int:
    """Approximate token count using tiktoken."""
    try:
        enc = tiktoken.get_encoding(model)
        return len(enc.encode(text))
    except Exception:
        return len(text) // 4

class TokenTracker:
    def __init__(self):
        self.calls = []
        self.total_prompt = 0
        self.total_completion = 0

    def record(self, label: str, prompt_text: str, completion_text: str):
        p = count_tokens(prompt_text)
        c = count_tokens(completion_text)
        self.calls.append({"label": label, "prompt": p, "completion": c, "total": p + c})
        self.total_prompt += p
        self.total_completion += c
        print(f"  [TOKENS] {label}: {p:,} in + {c:,} out = {p+c:,}")

    def summary(self):
        total = self.total_prompt + self.total_completion
        print(f"\n{'='*60}")
        print("[TOKEN USAGE SUMMARY]")
        print(f"{'='*60}")
        for call in self.calls:
            print(f"  {call['label']:<28} {call['prompt']:>6,} in  {call['completion']:>6,} out  {call['total']:>6,} total")
        print(f"{'─'*60}")
        print(f"  {'TOTAL':<28} {self.total_prompt:>6,} in  {self.total_completion:>6,} out  {total:>6,} total")
        print(f"{'='*60}")
        return total

# ---------------------------------------------------------------------------
# Shared index building
# ---------------------------------------------------------------------------
def load_and_build_index(embeddings, index_path="faiss_index_agent"):
    Path("data").mkdir(exist_ok=True)
    samples = {
        "japan_overview.txt": """Japan is a popular travel destination known for its mix of modern cities and traditional culture. 
The best time to visit for cherry blossoms (sakura) is typically late March to early April, depending on the region. 
Tokyo, Kyoto, and Osaka are the most common entry points for first-time visitors. 
Japan has excellent public transportation, including the Shinkansen bullet train.""",
        "cherry_blossoms.txt": """Cherry blossom season in Japan peaks in early to mid-April in Tokyo and Kyoto. 
Popular viewing spots include Ueno Park and Shinjuku Gyoen in Tokyo, and the Philosopher's Path and Maruyama Park in Kyoto. 
April weather is mild, with average temperatures of 12-18°C. Light jackets are recommended. 
Many festivals and hanami parties happen during this period.""",
        "vegetarian_food.txt": """Japan has growing vegetarian options, especially in major cities. 
Shojin ryori is traditional Buddhist vegetarian cuisine. 
Look for restaurants labeled "vegetarian" or "vegan" in Tokyo and Kyoto. 
Convenience stores offer onigiri, edamame, and some vegetarian bento options. 
Budget-friendly vegetarian meals can be found at chain restaurants like CoCo Ichibanya (curry) and many ramen shops with vegetable options.""",
        "budget_travel.txt": """A reasonable daily budget for a traveler in Japan is 10,000-15,000 JPY (about $70-100 USD) excluding accommodation. 
Hostel or budget hotel rooms in Tokyo/Kyoto cost 5,000-10,000 JPY per night. 
The Japan Rail Pass is useful for long-distance travel but may not be cost-effective for short trips. 
Eating at convenience stores, local markets, and lunch sets keeps food costs low. 
April is not peak season for most hotels outside of cherry blossom hotspots, so prices are moderate.""",
        "tokyo_kyoto_itinerary.txt": """A classic 4-day itinerary: Day 1-2 in Tokyo (Asakusa, Shibuya, teamLab), then Shinkansen to Kyoto for Days 3-4 (Fushimi Inari, Arashiyama, Gion). 
Cherry blossom spots can be added based on the exact dates in April. 
Vegetarian restaurants are easy to find via Google Maps or HappyCow. 
Total estimated cost for transport + food + attractions for 4 days: 40,000-60,000 JPY.""",
        "visa_rules.txt": """Most tourists from the US, EU, and many other countries can enter Japan visa-free for up to 90 days. 
Check the latest rules on the Ministry of Foreign Affairs website before travel. 
No special permits are needed for short tourist stays focused on sightseeing."""
    }
    texts, metadatas = [], []
    for name, content in samples.items():
        path = Path("data") / name
        path.write_text(content)
        texts.append(content)
        metadatas.append({"source": name, "id": name})

    splitter = RecursiveCharacterTextSplitter(chunk_size=400, chunk_overlap=50)
    chunks = splitter.create_documents(texts, metadatas=metadatas)
    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(index_path)
    return vectorstore

# ---------------------------------------------------------------------------
# Retrieval tool with tracing support
# ---------------------------------------------------------------------------
class RetrievalTool:
    def __init__(self, vectorstore):
        self.vectorstore = vectorstore
        self.seen_ids = set()

    def search(self, query: str, k: int = 6) -> List[Dict]:
        """Vector search with duplicate prevention and score tracking."""
        docs_with_scores = self.vectorstore.similarity_search_with_score(query, k=k)
        results = []
        for doc, score in docs_with_scores:
            chunk_id = f"{doc.metadata.get('source', 'unk')}_{hash(doc.page_content) % 10000}"
            if chunk_id not in self.seen_ids:
                self.seen_ids.add(chunk_id)
                results.append({
                    "text": doc.page_content,
                    "source": doc.metadata.get("source", "unknown"),
                    "id": chunk_id,
                    "score": float(score)
                })
        return results

# ---------------------------------------------------------------------------
# Agentic loop with detailed tracing
# ---------------------------------------------------------------------------
def agentic_rag(query: str, vectorstore, llm, max_hops: int = 3) -> str:
    retriever = RetrievalTool(vectorstore)
    all_context = []
    hops = 0
    current_query = query
    tracker = TokenTracker()

    plan_prompt_template = """Break the user's question into 1-3 simpler sub-questions that can be answered by searching a travel knowledge base.
Return only the sub-questions, one per line. If the question is already simple, return it as-is.

Question: {question}"""

    reflect_prompt_template = """You are reviewing retrieved context for a travel question.
Original question: {question}

Retrieved context so far:
{context}

Is this context sufficient to give a good answer? 
Reply with exactly one of: SUFFICIENT or NEED_MORE
If NEED_MORE, also list what is missing on the next line."""

    answer_prompt_template = """You are a helpful travel assistant. Answer the question using ONLY the context below.
Cite sources in brackets. If something is missing, say so.

Context:
{context}

Question: {question}

Answer:"""

    plan_prompt = ChatPromptTemplate.from_template(plan_prompt_template)
    reflect_prompt = ChatPromptTemplate.from_template(reflect_prompt_template)
    answer_prompt = ChatPromptTemplate.from_template(answer_prompt_template)

    plan_chain = plan_prompt | llm | StrOutputParser()
    reflect_chain = reflect_prompt | llm | StrOutputParser()
    answer_chain = answer_prompt | llm | StrOutputParser()

    print(f"\n{'='*60}")
    print(f"QUERY: {query}")
    print(f"{'='*60}")
    print(f"\n[Agent] Starting ReAct loop (max {max_hops} hops)")

    while hops < max_hops:
        hops += 1
        print(f"\n{'─'*50}")
        print(f"HOP {hops}/{max_hops}")
        print(f"{'─'*50}")

        # Reason / Plan
        if hops == 1:
            print("[Reason] Decomposing question...")
            plan_full = plan_prompt_template.format(question=current_query)
            sub_qs_raw = plan_chain.invoke({"question": current_query}).strip()
            tracker.record(f"Hop {hops} - Plan", plan_full, sub_qs_raw)

            sub_qs = sub_qs_raw.split("\n")
            sub_qs = [q.strip("- ").strip() for q in sub_qs if q.strip()]
            print(f"[Plan] Sub-questions:\n" + "\n".join(f"  • {sq}" for sq in sub_qs))
        else:
            sub_qs = [current_query]
            print(f"[Reason] Focusing on: {current_query}")

        # Act: retrieve
        hop_context = []
        for sq in sub_qs:
            print(f"\n[Act] Searching for: \"{sq}\"")
            hits = retriever.search(sq, k=5)
            hop_context.extend(hits)

            if hits:
                for i, h in enumerate(hits, 1):
                    print(f"  Chunk {i} | Source: {h['source']} | Score: {h['score']:.4f} | ID: {h['id']}")
                    preview = h['text'].strip().replace('\n', ' ')[:180]
                    print(f"    → {preview}{'...' if len(h['text']) > 180 else ''}")
            else:
                print("  → No new chunks (all already seen or none found)")

        all_context.extend(hop_context)
        print(f"\n[Observe] Added {len(hop_context)} new chunks this hop. Total unique so far: {len(all_context)}")

        # Reflect
        context_text = "\n\n".join(
            f"[{c['source']}] {c['text']}" for c in all_context[-12:]
        ) or "No context retrieved yet."

        print("\n[Reflect] Checking sufficiency...")
        reflect_full = reflect_prompt_template.format(question=query, context=context_text)
        reflection = reflect_chain.invoke({
            "question": query,
            "context": context_text
        }).strip()
        tracker.record(f"Hop {hops} - Reflect", reflect_full, reflection)

        print(f"[Reflect Result]\n{reflection}")

        if reflection.upper().startswith("SUFFICIENT"):
            print("\n[Stop] Sufficient context found. Ending loop.")
            break

        if hops < max_hops:
            lines = reflection.split("\n")
            if len(lines) > 1:
                current_query = lines[1].strip()
            else:
                current_query = query
            print(f"[Replan] Next focus: {current_query}")

    # Summary of all context used
    print(f"\n{'='*60}")
    print(f"[TRACE SUMMARY] Total unique chunks used: {len(all_context)}")
    print(f"{'='*60}")
    for i, c in enumerate(all_context, 1):
        print(f"{i}. [{c['source']}] (score: {c['score']:.4f})")

    # Final synthesis
    final_context = "\n\n".join(
        f"[{c['source']}] {c['text']}" for c in all_context
    ) or "No relevant context found."

    print("\n[Synthesize] Generating final answer from all collected context...")
    answer_full = answer_prompt_template.format(context=final_context, question=query)
    answer = answer_chain.invoke({
        "context": final_context,
        "question": query
    })
    tracker.record("Final Answer", answer_full, answer)

    # Token summary
    tracker.summary()

    return answer

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=== Agentic RAG Demo (ReAct + Reflection + Tracing) ===\n")

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"}
    )
    llm = ChatOllama(model="llama3.1:8b", temperature=0.2)

    index_path = "faiss_index_agent"
    if not Path(index_path).exists():
        vectorstore = load_and_build_index(embeddings, index_path)
    else:
        vectorstore = FAISS.load_local(index_path, embeddings, allow_dangerous_deserialization=True)

    print("Ask questions (type 'quit' to exit).")
    print("Tracing shows hops, retrieved chunks, reflection decisions, and context used.\n")

    while True:
        query = input("Question: ").strip()
        if query.lower() in ("quit", "exit", "q"):
            break
        if not query:
            continue
        result = agentic_rag(query, vectorstore, llm, max_hops=3)
        print("\n=== FINAL ANSWER ===")
        print(result)
        print("=" * 60)
