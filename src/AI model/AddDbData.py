import chromadb

persistentDataPath = "src/VectorDb/Data"
chroma_client = chromadb.PersistentClient(path=persistentDataPath) #client isntance
collection = chroma_client.get_or_create_collection(
    name="test_Collector",
    # Optional: specify the embedding function if you're not using the default
    # embedding_function=your_custom_embedding_function 
)

collection.add( # test data for the DB
    documents=[
        "This is a document about machine learning",
        "This is another document about data science",
        "A third document about artificial intelligence"
    ],
    metadatas=[
        {"source": "test1"},
        {"source": "test2"},
        {"source": "test3"}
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
