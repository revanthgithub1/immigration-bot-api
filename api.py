from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from dotenv import load_dotenv
import os
from openai import OpenAI
from pinecone import Pinecone

# Load environment variables
load_dotenv()

# Initialize FastAPI app
app = FastAPI(
    title="Immigration Bot API",
    description="RAG-powered UK Immigration chatbot API",
    version="1.0.0"
)

# Initialize OpenAI and Pinecone
client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
pc = Pinecone(api_key=os.getenv('PINECONE_API_KEY'))
index = pc.Index(os.getenv('PINECONE_INDEX'))

# CORS - Allow your subdomain to call this API
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, replace with your actual subdomain
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Request/Response models
class ChatRequest(BaseModel):
    question: str

class ChatResponse(BaseModel):
    answer: str
    sources: list

def create_embedding(text):
    """Generate embedding for search query"""
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )
    return response.data[0].embedding

def search_and_answer(question: str):
    """RAG pipeline: Search Pinecone + Generate answer"""
    
    # Search Pinecone
    query_embedding = create_embedding(question)
    results = index.query(
        vector=query_embedding, 
        top_k=3, 
        include_metadata=True
    )
    
    if not results['matches']:
        return "I couldn't find relevant information to answer your question.", []
    
    # Extract context and sources
    context_chunks = []
    sources = []
    
    for match in results['matches']:
        chunk_text = match['metadata'].get('text', '')
        source = match['metadata'].get('source', 'Unknown')
        chunk_num = match['metadata'].get('chunk_num', '?')
        
        context_chunks.append(chunk_text)
        sources.append({
            "source": source,
            "chunk": chunk_num,
            "relevance": round(match['score'], 3)
        })
    
    # Combine context
    combined_context = "\n\n".join(context_chunks)
    
    # Generate answer with OpenAI
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {
                "role": "system", 
                "content": "You are a helpful UK Immigration assistant. Answer questions accurately based ONLY on the provided context from official UK Immigration documents. If the answer is not in the context, say so politely."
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
    return answer, sources

# API Endpoints
@app.get("/")
def root():
    """API health check"""
    return {
        "message": "Immigration Bot API is running",
        "status": "healthy",
        "version": "1.0.0"
    }

@app.post("/chat", response_model=ChatResponse)
def chat(request: ChatRequest):
    """Chat endpoint - answer immigration questions"""
    try:
        if not request.question or len(request.question.strip()) == 0:
            raise HTTPException(status_code=400, detail="Question cannot be empty")
        
        answer, sources = search_and_answer(request.question)
        return ChatResponse(answer=answer, sources=sources)
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error processing request: {str(e)}")

@app.get("/health")
def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "service": "immigration-bot-api"}

# Run server
if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
