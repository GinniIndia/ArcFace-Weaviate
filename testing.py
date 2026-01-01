import weaviate
import weaviate.classes as wvc

# client = weaviate.connect_to_local()
client = weaviate.connect_to_custom(
    http_host="localhost",
    http_port=8080,
    http_secure=False,
    grpc_host="localhost",
    grpc_port=50051,
    grpc_secure=False
)
try:
    # First, delete the existing collection if it exists
    try:
        client.collections.delete("Photo")
        print("✅ Deleted existing Photo collection")
    except:
        print("No existing Photo collection to delete")

    # Create new collection with correct dimension
    client.collections.create(
        name="Photo",
        vectorizer_config=wvc.config.Configure.Vectorizer.none(),
        properties=[
            wvc.config.Property(
                name="name",
                data_type=wvc.config.DataType.TEXT
            ),
            wvc.config.Property(
                name="path",
                data_type=wvc.config.DataType.TEXT
            )
        ],
        # Specify vector dimensions for 512D embeddings
        vector_index_config=wvc.config.Configure.VectorIndex.hnsw(
            distance_metric=wvc.config.VectorDistances.COSINE,
            vector_cache_max_objects=100000
        )
    )

    print("✅ Created Photo collection ready for 512-dimensional vectors")

finally:
    client.close()