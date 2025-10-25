from dotenv import load_dotenv
import os
from openai import OpenAI
from pinecone import Pinecone

# Load environment variables
load_dotenv()

print("🔍 Testing API connections...\n")

# Test OpenAI
print("1. Testing OpenAI...")
try:
    client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[{"role": "user", "content": "Say hello!"}],
        max_tokens=10
    )
    print("✅ OpenAI connected!")
    print(f"   Response: {response.choices[0].message.content}\n")
except Exception as e:
    print(f"❌ OpenAI error: {e}\n")

# Test Pinecone
print("2. Testing Pinecone...")
try:
    pc = Pinecone(api_key=os.getenv('PINECONE_API_KEY'))
    index = pc.Index(os.getenv('PINECONE_INDEX'))
    stats = index.describe_index_stats()
    print("✅ Pinecone connected!")
    print(f"   Index: {os.getenv('PINECONE_INDEX')}")
    print(f"   Vectors: {stats['total_vector_count']}\n")
except Exception as e:
    print(f"❌ Pinecone error: {e}\n")

print("🎉 Setup complete!")
