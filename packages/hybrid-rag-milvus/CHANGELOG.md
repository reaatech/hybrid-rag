# Changelog

## 2.0.2

### Patch Changes

- [#263](https://github.com/reaatech/hybrid-rag/pull/263) [`b30dd84`](https://github.com/reaatech/hybrid-rag/commit/b30dd84343f3f15e75066fb8d454f141476f6c8f) Thanks [@reaatech](https://github.com/reaatech)! - Escape backslashes, single quotes, and control characters in Milvus field keys and Milvus/Vespa string values to prevent filter-expression injection.

## 2.0.1

### Patch Changes

- [#244](https://github.com/reaatech/hybrid-rag/pull/244) [`f726b12`](https://github.com/reaatech/hybrid-rag/commit/f726b122d24886705249c19f5404f712ae56d195) Thanks [@reaatech](https://github.com/reaatech)! - Prepare the synchronized 2.0.1 source release for all public packages, including the adapters absent from the existing npm 0.1.x line. Update workspace tooling, runtime dependencies, and transitive security floors.
- Updated dependencies [[`f726b12`](https://github.com/reaatech/hybrid-rag/commit/f726b122d24886705249c19f5404f712ae56d195)]:
  - @reaatech/hybrid-rag@2.0.1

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

## v2.0.0 (2026-06-07)

### Added

- Initial Milvus / Zilliz Cloud adapter implementation
- VectorStoreAdapter interface compliance
- StandardFilter translation
- Unit tests and contract tests
