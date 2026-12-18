---
'@reaatech/hybrid-rag-pipeline': patch
'@reaatech/hybrid-rag-qdrant': patch
---

Make Qdrant and pipeline initialization retryable after transient failures, propagate Qdrant collection lookup errors, preserve arbitrary point IDs through deterministic UUID v5 mapping, decode legacy and nested payload fields, and support numeric scroll cursors.
