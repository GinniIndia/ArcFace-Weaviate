# ArcFace-Weaviate :

Step 1. Setup up Weaviate Db using docker-compose.yml
```shell
version: '3.4'
services:
  weaviate:
    image: semitechnologies/weaviate:1.35.2
    ports:
      - "8080:8080"
      - "50051:50051"
    environment:
      QUERY_DEFAULTS_LIMIT: 20
      AUTHENTICATION_ANONYMOUS_ACCESS_ENABLED: 'true'
      PERSISTENCE_DATA_PATH: "/var/lib/weaviate"
      DEFAULT_VECTORIZER_MODULE: "none"  # or "text2vec-openai", "text2vec-cohere", etc.
      ENABLE_MODULES: "text2vec-openai"  # optional modules
      OPENAI_APIKEY: "${OPENAI_APIKEY}"  # optional, for OpenAI module
      CLUSTER_HOSTNAME: 'node1'
    volumes:
      - ./weaviate_data:/var/lib/weaviate
    restart: on-failure:0
```
Step 2. pip install -r requirements.txt
   
Step 3. python main.py
   

