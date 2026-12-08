"""
Traditional RAG (Classic Pipeline) with Tracing
===============================================
One retrieval → one generation. No loops, no decisions.
Shows exactly which chunks were retrieved and their sources before answering.

Setup:
1. Install Ollama and pull a model: ollama pull llama3.1:8b
2. pip install -r requirements.txt
3. python traditional_rag.py
"""

import os
from pathlib import Path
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
    """Approximate token count using tiktoken (good enough for local comparison)."""
    try:
        enc = tiktoken.get_encoding(model)
        return len(enc.encode(text))
    except Exception:
        # Fallback rough estimate
        return len(text) // 4

def print_token_usage(prompt_text: str, completion_text: str, label: str = "LLM Call"):
    prompt_tokens = count_tokens(prompt_text)
    completion_tokens = count_tokens(completion_text)
    total = prompt_tokens + completion_tokens
    print(f"\n[TOKENS] {label}")
    print(f"  Prompt:     {prompt_tokens:,} tokens")
    print(f"  Completion: {completion_tokens:,} tokens")
    print(f"  Total:      {total:,} tokens")
    return total

# ---------------------------------------------------------------------------
# 1. Load and chunk documents
# ---------------------------------------------------------------------------
def load_documents(data_dir: str = "data") -> list:
    Path(data_dir).mkdir(exist_ok=True)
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
    docs = []
    for name, content in samples.items():
        path = Path(data_dir) / name
        path.write_text(content)
        docs.append({"source": name, "content": content})
    return docs

# ---------------------------------------------------------------------------
# 2. Build FAISS index (run once)
# ---------------------------------------------------------------------------
def build_index(docs, embeddings, index_path="faiss_index"):
    texts = [d["content"] for d in docs]
    metadatas = [{"source": d["source"]} for d in docs]

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=400,
        chunk_overlap=50,
        separators=["\n\n", "\n", ". ", " "]
    )
    chunks = splitter.create_documents(texts, metadatas=metadatas)

    vectorstore = FAISS.from_documents(chunks, embeddings)
    vectorstore.save_local(index_path)
    print(f"Index built with {len(chunks)} chunks → {index_path}")
    return vectorstore

# ---------------------------------------------------------------------------
# 3. Traditional RAG with explicit tracing
# ---------------------------------------------------------------------------
def run_traditional_rag(query: str, vectorstore, llm, k: int = 4):
    print(f"\n{'='*60}")
    print(f"QUERY: {query}")
    print(f"{'='*60}")

    # --- TRACE: Retrieval ---
    print(f"\n[TRACE] Retrieving top-{k} chunks...")
    docs_with_scores = vectorstore.similarity_search_with_score(query, k=k)

    retrieved_chunks = []
    for i, (doc, score) in enumerate(docs_with_scores, 1):
        source = doc.metadata.get("source", "unknown")
        text = doc.page_content.strip()
        retrieved_chunks.append((source, text, score))
        print(f"\n  Chunk {i} | Source: {source} | Distance: {score:.4f}")
        print(f"  Text: {text[:300]}{'...' if len(text) > 300 else ''}")

    if not retrieved_chunks:
        print("[TRACE] No chunks retrieved.")
        return "No relevant information found."

    # Format context
    context = "\n\n".join(
        f"[{source}] {text}" for source, text, _ in retrieved_chunks
    )

    # Build the exact prompt that will be sent
    prompt_template = """You are a helpful travel assistant. Answer the question using ONLY the context below.
If the context does not contain enough information, say so clearly.

Context:
{context}

Question: {question}

Answer:"""
    full_prompt = prompt_template.format(context=context, question=query)

    # --- TRACE: Generation ---
    print(f"\n[TRACE] Generating answer from {len(retrieved_chunks)} chunks...\n")

    prompt = ChatPromptTemplate.from_template(prompt_template)
    chain = prompt | llm | StrOutputParser()
    answer = chain.invoke({"context": context, "question": query})

    # Token usage
    print_token_usage(full_prompt, answer, label="Traditional RAG Generation")

    return answer

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=== Traditional RAG Demo (with Tracing) ===\n")

    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"}
    )

    llm = ChatOllama(model="llama3.1:8b", temperature=0.1)

    index_path = "faiss_index"
    if not Path(index_path).exists():
        docs = load_documents()
        vectorstore = build_index(docs, embeddings, index_path)
    else:
        vectorstore = FAISS.load_local(index_path, embeddings, allow_dangerous_deserialization=True)

    print("Ask questions (type 'quit' to exit).")
    print("Tracing will show retrieved chunks before the answer.\n")

    while True:
        query = input("Question: ").strip()
        if query.lower() in ("quit", "exit", "q"):
            break
        if not query:
            continue

        answer = run_traditional_rag(query, vectorstore, llm, k=4)
        print("\n=== ANSWER ===")
        print(answer)
        print("-" * 60)
