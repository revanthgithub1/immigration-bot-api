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
    """Generate embedding for text"""
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )
    return response.data[0].embedding

def search_knowledge_base(query, top_k=3):
    """Search Pinecone for relevant chunks"""
    query_embedding = create_embedding(query)
    results = index.query(vector=query_embedding, top_k=top_k, include_metadata=True)
    return results

def answer_question(question):
    """RAG: Retrieve relevant chunks and generate answer"""
    print(f"\n🔍 Question: {question}\n")
    
    # Search for relevant chunks
    search_results = search_knowledge_base(question, top_k=3)
    
    if not search_results['matches']:
        return "No relevant information found."
    
    # Extract text from top matches
    context_chunks = []
    print("📚 Retrieved chunks:")
    for i, match in enumerate(search_results['matches']):
        chunk_text = match['metadata'].get('text', '')
        score = match['score']
        print(f"  [{i+1}] Score: {score:.3f} | {chunk_text[:100]}...")
        context_chunks.append(chunk_text)
    
    # Combine context
    context = "\n\n".join(context_chunks)
    
    # Generate answer with OpenAI
    print("\n🤖 Generating answer...\n")
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are a helpful UK immigration assistant. Answer questions based only on the provided context from the UK Immigration White Paper."},
            {"role": "user", "content": f"Context:\n{context}\n\nQuestion: {question}\n\nAnswer:"}
        ],
        temperature=0.7,
        max_tokens=300
    )
    
    answer = response.choices[0].message.content
    return answer

if __name__ == "__main__":
    # Test questions
    questions = [
        "What are the main goals of UK immigration policy?",
        "What changes are proposed for skilled workers?",
        "How will the system handle family visas?"
    ]
    
    for question in questions:
        answer = answer_question(question)
        print(f"💡 Answer: {answer}\n")
        print("-" * 80)
