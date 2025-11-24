import chromadb
from chromadb.utils import embedding_functions

ollama_ef = embedding_functions.OllamaEmbeddingFunction( # creates the Ollama embed function
    url="http://localhost:11434/api/embeddings",
    model_name="mxbai-embed-large"
)

persistentDataPath = "src/VectorDb/Data"
chroma_client = chromadb.PersistentClient(path=persistentDataPath) #client isntance
collection = chroma_client.get_or_create_collection(
    name="test_Collector",
    # Optional: specify the embedding function if you're not using the default
    embedding_function= ollama_ef
)

collection.add( # test data for the DB
    documents=[
        "testing doc 4",
        "testing doc 5",
        "testing doc 6"
    ],
    metadatas=[
        {"source": "test4"},
        {"source": "test5"},
        {"source": "test6"}
    ],
    ids=[
        "id1",
        "id2",
        "id3"
    ]
)
print("--- Data added Successfully to DB ---")
#huggingModel = 

""""
results = collection.query( # retreive data from DB
    query_texts=[
        "This is a query about machine learning and data science"
    ],
    n_results=2
)

print(results)
print(collection.count()) # number of documents in the collection
print("working, aaaaaaah!")
"""
