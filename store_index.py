from src.helper import load_pdf,text_split,download_huggingface_embeddings
from pinecone.grpc import PineconeGRPC as Pinecone
from pinecone import ServerlessSpec
from langchain_pinecone import PineconeVectorStore
from dotenv import load_dotenv
import os 


# Load environment variables from a .env file
load_dotenv()

# Access an environment variable
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY")
os.environ["PINECONE_API_KEY"]=PINECONE_API_KEY


extracted_data = load_pdf(data="Data/")
text_chunks=text_split(extracted_data)
embeddings = download_huggingface_embeddings()

#pc = Pinecone(api_key="cead5471-f04c-4ec8-acfe-c6d9132564f5")
pc = Pinecone(api_key=PINECONE_API_KEY)

index_name = "medical-chatbot"
pc.create_index(
    name=index_name,
    dimension=384,
    metric="cosine",
    spec=ServerlessSpec(
        cloud='aws', 
        region='us-east-1'
        
    ) 
)

docsearch = PineconeVectorStore.from_documents(
    documents=text_chunks,
    index_name=index_name,
    embedding=embeddings
)
