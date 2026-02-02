
import ollama
import chromadb
import re

def queryModel(model_name, prompt, options={}):
    try:
        response = ollama.generate(
            model=model_name,
            prompt=prompt,
            options=options
        )
        return response['response']
    except ollama.ResponseError as e:
        print(f"Error: {e}")
        return None
    
def query_to_Vector(path, client, collection_name, query): # converts query to a vector
    DataPath = path
    chroma_client = client
    collection = chroma_client.get_collection(name=collection_name)
    embed_response = ollama.embed( # vector generation
        model = "mxbai-embed-large", # embedding model
        input = query
    )
    query_embedding = embed_response['embeddings'][0] 
    return collection, query_embedding
    
def db_return(collection, query_vector):
    results = collection.query(
        query_embeddings=[query_vector],
        n_results=2, # top n relevant results
    )
    return results

model_name = "hf.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF:Q4_K_M"
#"hf.co/bartowski/Meta-Llama-3.1-8B-Instruct-GGUF:Q4_K_M"
#"hf.co/unsloth/DeepSeek-R1-Distill-Llama-8B-GGUF:Q4_K_M"  ntu
context = "this is a test context for the ollama model"
query = "are you running locally, if so where are you stored?"

print("---- DB Preprocessing ----")
# --- DB Preprocessing: ---

##DataPath = "src/VectorDb/Data"
##chroma_client = chromadb.PersistentClient(path=DataPath) #client isntance
##collection,query_vector = query_to_Vector(DataPath, chroma_client, "test_Collector", query)

modelName = ""


print("---- DB Retrieval ----")
# ---DB Retrieval: ---


##retreived_data = db_return(collection, query_vector)

print("---- Prompt Construction & API Model Call ----")
# --- Prompt Construction & API Model Call: ---
prompt = f"/no_think Context: {context}\n\nQuestion: {query}\n\nAnswer only based on the provided context. \n\nRelevant Information from Vector DB: "
##{retreived_data}
ModelResponse = queryModel(model_name, prompt, options={"max_tokens": 500}) 
print("---- Model Response ----")
print(ModelResponse)

