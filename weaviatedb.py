import weaviate
import weaviate.classes as wvc

class WeaviateDb:
    def __init__(self):
        self.client = weaviate.connect_to_custom(
            http_host="localhost",
            http_port=8080,
            http_secure=False,
            grpc_host="localhost",
            grpc_port=50051,
            grpc_secure=False
        )

    def create_collection(self, collection_name):
        self.client.collections.create(
            name=collection_name,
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
        return f"collection {collection_name} created success!"

    def insert_to_collection(self, collection_name, name, path, embedding_vector):
        photo_collection = self.client.collections.get(collection_name)
        photo_collection.data.insert(
            properties={
                "name": name,
                "path": path
            },
            vector=embedding_vector  # Your 384-dim embedding
        )
        return f"insert into collection {collection_name} success!"

    def read_from_collection(self, collection_name, embedding_vector):
        photo_collection = self.client.collections.get(collection_name)

        # FAST similarity search using the HNSW index!
        results = photo_collection.query.near_vector(
            near_vector=embedding_vector,
            limit=1,
            return_metadata=wvc.query.MetadataQuery(distance=True)
        )

        # Results are returned in milliseconds thanks to indexing
        for photo in results.objects:
            distance = photo.metadata.distance
            similarity = 1.0 - (distance / 2.0)
            return photo.properties['name'], photo.properties['path'], similarity
