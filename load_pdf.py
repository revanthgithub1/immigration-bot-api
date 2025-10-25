from dotenv import load_dotenv
import os
from openai import OpenAI
from pinecone import Pinecone
import pdfplumber
import time

# Load environment variables
load_dotenv()

client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
pc = Pinecone(api_key=os.getenv('PINECONE_API_KEY'))
index = pc.Index(os.getenv('PINECONE_INDEX'))

PDF_FILE = "UK Immigration White Paper.pdf"

def extract_text_from_pdf(filename):
    all_text = []
    with pdfplumber.open(filename) as pdf:
        for page_num, page in enumerate(pdf.pages):
            text = page.extract_text()
            if text:
                all_text.append(text)
    return "\n".join(all_text)

def chunk_text(text, chunk_size=800):
    paragraphs = text.split('\n')
    chunks = []
    current_chunk = ''
    for para in paragraphs:
        if len(current_chunk) + len(para) < chunk_size:
            current_chunk += para + '\n'
        else:
            chunks.append(current_chunk.strip())
            current_chunk = para + '\n'
    if current_chunk.strip():
        chunks.append(current_chunk.strip())
    return chunks

def create_embedding(text):
    response = client.embeddings.create(
        model="text-embedding-3-small",
        input=text
    )
    return response.data[0].embedding

def load_pdf_to_pinecone():
    print(f"🔍 Extracting text from {PDF_FILE} ...")
    full_text = extract_text_from_pdf(PDF_FILE)
    chunks = chunk_text(full_text, chunk_size=800)
    print(f"Split into {len(chunks)} chunks.")
    vectors = []
    for i, chunk in enumerate(chunks):
        print(f"Processing chunk {i+1}/{len(chunks)} ...")
        embedding = create_embedding(chunk)
        vectors.append({
            "id": f"pdf_chunk_{i+1}",
            "values": embedding,
            "metadata": {
                "source": PDF_FILE,
                "chunk_num": i+1,
                "text": chunk[:500]
            }
        })
        time.sleep(0.4)
    print("📤 Uploading to Pinecone ...")
    index.upsert(vectors=vectors)
    time.sleep(2)
    stats = index.describe_index_stats()
    print(f"✅ Successfully loaded {stats['total_vector_count']} chunks!")
    print(f"📊 Index stats: {stats}")

if __name__ == "__main__":
    try:
        load_pdf_to_pinecone()
        print("\n🎉 PDF data loading complete!")
    except Exception as e:
        print(f"\n❌ Error: {e}")
