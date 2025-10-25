from dotenv import load_dotenv
import os
from openai import OpenAI
from pinecone import Pinecone

# Load environment variables
load_dotenv()

client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
pc = Pinecone(api_key=os.getenv('PINECONE_API_KEY'))
index = pc.Index(os.getenv('PINECONE_INDEX'))

def create_embedding(text):
    """Generate embedding for search query"""
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )
    return response.data[0].embedding

def search_documents(query, top_k=3):
    """Search Pinecone for relevant document chunks"""
    query_embedding = create_embedding(query)
    results = index.query(
        vector=query_embedding, 
        top_k=top_k, 
        include_metadata=True
    )
    return results

def answer_question(question):
    """RAG pipeline: Retrieve + Generate answer"""
    
    # Step 1: Search for relevant chunks
    search_results = search_documents(question, top_k=3)
    
    if not search_results['matches']:
        return "❌ No relevant information found in the knowledge base."
    
    # Step 2: Extract context from search results
    context_chunks = []
    print("\n📚 Retrieved Context:")
    for i, match in enumerate(search_results['matches']):
        chunk_text = match['metadata'].get('text', '')
        score = match['score']
        source = match['metadata'].get('source', 'Unknown')
        chunk_num = match['metadata'].get('chunk_num', '?')
        
        print(f"  [{i+1}] Relevance: {score:.3f} | Source: {source} (Chunk {chunk_num})")
        print(f"      Preview: {chunk_text[:150]}...")
        context_chunks.append(chunk_text)
    
    # Combine all context
    combined_context = "\n\n".join(context_chunks)
    
    # Step 3: Generate answer using OpenAI with context
    print("\n🤖 Generating answer...\n")
    
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system", 
                "content": "You are a helpful UK Immigration assistant. Answer questions accurately based ONLY on the provided context from official UK Immigration documents. If the answer is not in the context, say so."
            },
            {
                "role": "user", 
                "content": f"""Context from UK Immigration White Paper:
{combined_context}

Question: {question}

Please provide a clear, accurate answer based on the context above."""
            }
        ],
        temperature=0.7,
        max_tokens=400
    )
    
    answer = response.choices[0].message.content
    return answer

def interactive_chat():
    """Interactive chatbot mode"""
    print("=" * 80)
    print("🤖 UK Immigration Chatbot - Powered by RAG (Retrieval-Augmented Generation)")
    print("=" * 80)
    print("Ask me anything about UK immigration policy!")
    print("Type 'exit' or 'quit' to end the conversation.\n")
    
    while True:
        question = input("You: ").strip()
        
        if question.lower() in ['exit', 'quit', 'bye']:
            print("\n👋 Goodbye! Thanks for using the Immigration Chatbot.")
            break
        
        if not question:
            continue
        
        print(f"\n🔍 Searching knowledge base for: '{question}'")
        answer = answer_question(question)
        print(f"\n💡 Answer:\n{answer}\n")
        print("-" * 80)

if __name__ == "__main__":
    interactive_chat()
