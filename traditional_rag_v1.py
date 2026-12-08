"""
Traditional RAG (Classic Pipeline)
==================================
One retrieval → one generation. No loops, no decisions.
Based on the "Traditional RAG" foundation described in the article.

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
from langchain_core.runnables import RunnablePassthrough
from langchain_text_splitters import RecursiveCharacterTextSplitter

# ---------------------------------------------------------------------------
# 1. Load and chunk documents
# ---------------------------------------------------------------------------
def load_documents(data_dir: str = "data") -> list:
    Path(data_dir).mkdir(exist_ok=True)
    # Write sample documents if they don't exist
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
# 3. Traditional RAG chain
# ---------------------------------------------------------------------------
def create_traditional_rag(vectorstore, llm):
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4})

    prompt = ChatPromptTemplate.from_template("""
You are a helpful travel assistant. 

Context:
{context}

Question: {question}

Answer:""")

    def format_docs(docs):
        return "\n\n".join(f"[{d.metadata.get('source', 'unknown')}] {d.page_content}" for d in docs)

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    print("=== Traditional RAG Demo ===\n")

    # Local embeddings (no API needed)
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"}
    )

    # Local LLM via Ollama
    llm = ChatOllama(model="llama3.1:8b", temperature=0.1)

    # Build or load index
    index_path = "faiss_index"
    if not Path(index_path).exists():
        docs = load_documents()
        vectorstore = build_index(docs, embeddings, index_path)
    else:
        vectorstore = FAISS.load_local(index_path, embeddings, allow_dangerous_deserialization=True)

    rag_chain = create_traditional_rag(vectorstore, llm)

    # Interactive loop
    print("Ask questions (type 'quit' to exit). Traditional RAG does one retrieval only.\n")
    while True:
        query = input("Question: ").strip()
        if query.lower() in ("quit", "exit", "q"):
            break
        if not query:
            continue
        print("\nAnswer:")
        print(rag_chain.invoke(query))
        print("-" * 60)
