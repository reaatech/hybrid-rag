import { randomUUID } from 'node:crypto';
import { describe, expect, it } from 'vitest';
import { QdrantClientWrapper } from './qdrant-client.js';

const qdrantUrl = process.env.QDRANT_URL;

describe.skipIf(!qdrantUrl)('QdrantClientWrapper integration', () => {
  it('round-trips arbitrary and UUID IDs with compatible payloads and numeric cursors', async () => {
    const collectionName = `hybrid-rag-test-${randomUUID()}`;
    const existingUuid = randomUUID();
    const wrapper = new QdrantClientWrapper({
      url: qdrantUrl!,
      apiKey: process.env.QDRANT_API_KEY,
      collectionName,
      vectorSize: 3,
    });

    try {
      await wrapper.initialize();
      await wrapper.upsertBatch([
        {
          id: 'chunk-001-0',
          vector: [1, 0, 0],
          payload: {
            documentId: 'doc-1',
            content: 'Canonical content',
            metadata: { department: 'engineering', nested: 'preserved' },
          },
        },
        {
          id: existingUuid,
          vector: [0, 1, 0],
          payload: { text: 'Legacy text', metadata: { documentId: 'doc-2' } },
        },
      ]);

      const filtered = await wrapper.search({
        vector: [1, 0, 0],
        topK: 10,
        filter: { 'metadata.department': { $eq: 'engineering' } },
      });
      expect(filtered).toHaveLength(1);
      expect(filtered[0]).toMatchObject({
        chunkId: 'chunk-001-0',
        documentId: 'doc-1',
        content: 'Canonical content',
        metadata: { department: 'engineering', nested: 'preserved' },
      });
      expect(filtered[0].metadata).not.toHaveProperty('_hybridRagId');

      const firstPage = await wrapper.scanPoints(collectionName, { batchSize: 1 });
      expect(firstPage.points).toHaveLength(1);
      expect(firstPage.nextCursor).toBeDefined();
      const secondPage = await wrapper.scanPoints(collectionName, {
        batchSize: 1,
        cursor: firstPage.nextCursor,
      });
      expect(secondPage.points).toHaveLength(1);
      expect(secondPage.nextCursor).toBeUndefined();

      const points = [...firstPage.points, ...secondPage.points];
      expect(points.map((point) => point.id).sort()).toEqual(['chunk-001-0', existingUuid].sort());
      const arbitraryPoint = points.find((point) => point.id === 'chunk-001-0');
      const uuidPoint = points.find((point) => point.id === existingUuid);
      expect(arbitraryPoint?.payload).not.toHaveProperty('_hybridRagId');
      expect(uuidPoint?.payload).not.toHaveProperty('_hybridRagId');
      expect(uuidPoint?.payload.documentId).toBe('doc-2');
    } finally {
      await wrapper.deleteCollection(collectionName);
    }
  }, 30_000);
});
