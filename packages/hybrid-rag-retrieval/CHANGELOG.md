# @reaatech/hybrid-rag-retrieval

## 2.0.1

### Patch Changes

- [#244](https://github.com/reaatech/hybrid-rag/pull/244) [`f726b12`](https://github.com/reaatech/hybrid-rag/commit/f726b122d24886705249c19f5404f712ae56d195) Thanks [@reaatech](https://github.com/reaatech)! - Prepare the synchronized 2.0.1 source release for all public packages, including the adapters absent from the existing npm 0.1.x line. Update workspace tooling, runtime dependencies, and transitive security floors.
- Updated dependencies [[`f726b12`](https://github.com/reaatech/hybrid-rag/commit/f726b122d24886705249c19f5404f712ae56d195), [`f726b12`](https://github.com/reaatech/hybrid-rag/commit/f726b122d24886705249c19f5404f712ae56d195)]:
  - @reaatech/hybrid-rag-qdrant@2.0.1
  - @reaatech/hybrid-rag@2.0.1
  - @reaatech/hybrid-rag-azure-ai-search@2.0.1
  - @reaatech/hybrid-rag-chroma@2.0.1
  - @reaatech/hybrid-rag-elasticsearch@2.0.1
  - @reaatech/hybrid-rag-embedding@2.0.1
  - @reaatech/hybrid-rag-ingestion@2.0.1
  - @reaatech/hybrid-rag-lancedb@2.0.1
  - @reaatech/hybrid-rag-milvus@2.0.1
  - @reaatech/hybrid-rag-mongodb@2.0.1
  - @reaatech/hybrid-rag-observability@2.0.1
  - @reaatech/hybrid-rag-opensearch@2.0.1
  - @reaatech/hybrid-rag-pgvector@2.0.1
  - @reaatech/hybrid-rag-pinecone@2.0.1
  - @reaatech/hybrid-rag-redis@2.0.1
  - @reaatech/hybrid-rag-supabase@2.0.1
  - @reaatech/hybrid-rag-vespa@2.0.1
  - @reaatech/hybrid-rag-weaviate@2.0.1

## 2.0.0

### Major Changes

- v2.0.0: multi-vector-DB adapter architecture.

  This release introduces a provider-agnostic vector store layer with adapters for
  Qdrant, Pinecone, Weaviate, Chroma, pgvector, Milvus, Redis, MongoDB, LanceDB,
  Elasticsearch, OpenSearch, Vespa, Supabase, and Azure AI Search.

  BREAKING: the top-level `qdrantUrl` / `qdrantApiKey` configuration fields are
  replaced by a structured `vectorStore` config (e.g. `vectorStore: { provider: "qdrant", url, apiKey }`).
  The deprecated `qdrantUrl` / `qdrantApiKey` fields are removed in v3.0.0; see the
  migration guide for the upgrade path.

### Patch Changes

- Updated dependencies []:
  - @reaatech/hybrid-rag@2.0.0
  - @reaatech/hybrid-rag-azure-ai-search@2.0.0
  - @reaatech/hybrid-rag-chroma@2.0.0
  - @reaatech/hybrid-rag-elasticsearch@2.0.0
  - @reaatech/hybrid-rag-embedding@2.0.0
  - @reaatech/hybrid-rag-ingestion@2.0.0
  - @reaatech/hybrid-rag-lancedb@2.0.0
  - @reaatech/hybrid-rag-milvus@2.0.0
  - @reaatech/hybrid-rag-mongodb@2.0.0
  - @reaatech/hybrid-rag-observability@2.0.0
  - @reaatech/hybrid-rag-opensearch@2.0.0
  - @reaatech/hybrid-rag-pgvector@2.0.0
  - @reaatech/hybrid-rag-pinecone@2.0.0
  - @reaatech/hybrid-rag-qdrant@2.0.0
  - @reaatech/hybrid-rag-redis@2.0.0
  - @reaatech/hybrid-rag-supabase@2.0.0
  - @reaatech/hybrid-rag-vespa@2.0.0
  - @reaatech/hybrid-rag-weaviate@2.0.0

## 0.1.1

### Patch Changes

- Updated dependencies [[`55e0f72`](https://github.com/reaatech/hybrid-rag/commit/55e0f7262f7641d700c04457fe6752c1ba9b4070)]:
  - @reaatech/hybrid-rag-observability@0.1.1
  - @reaatech/hybrid-rag-ingestion@0.1.1
