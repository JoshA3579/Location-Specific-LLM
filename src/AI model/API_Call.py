
import ollama
import chromadb
import re

model_name = "deepseek-budget"
#"hf.co/unsloth/DeepSeek-R1-Distill-Llama-8B-GGUF:Q4_K_M"  
context = "this is a test context for the ollama model"
query = "can you mention the RAG content you where given and what you know about it?"

print("---- DB Preprocessing ----")
# --- DB Preprocessing: ---
DataPath = "src/VectorDb/Data"
chroma_client = chromadb.PersistentClient(path=DataPath) #client isntance
collection = chroma_client.get_collection(name="test_Collector")
embed_response = ollama.embed( # vector generation
    model = "mxbai-embed-large", # embedding model
    input = query
)
query_embedding = embed_response['embeddings'][0] 

print("---- DB Retrieval ----")
# ---DB Retrieval: ---
results = collection.query(
    query_embeddings=[query_embedding],
    n_results=2, # top n relevant results

    
)
retreived_data = results['documents'][0] # get documents from results

print("---- Prompt Construction & API Model Call ----")
# --- Prompt Construction & API Model Call: ---
prompt = f"/no_think Context: {context}\n\nQuestion: {query}\n\nAnswer only based on the provided context. \n\nRelevant Information from Vector DB: {retreived_data}"
try:
    response = ollama.generate( # API Call
        model = model_name,
        prompt = prompt,
        options = {} # empty for now
    )

    No_Think_Response = re.sub(".*?<**Final Answer**>\n?", '', response["response"], flags=re.DOTALL).strip()
    #shows the answer(for the user)

    print("--- LLM Response ---")
    print(No_Think_Response)

except ollama.ResponseError as e: # Error Handling
    print(f"Error: {e}")
    print("ErroorrrrRror!!")

