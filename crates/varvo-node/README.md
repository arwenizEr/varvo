# varvo

Disk-native memory for AI agents. One folder on an ordinary filesystem replaces the vector database, cache, summarizer and state store an agent usually needs: memories live in cluster folders chosen by meaning, fade into shorter gists as they go unused (the old versions archived, never lost), and recall reads through the operating system's page cache. Writes are crash-safe (kill -9 tested on APFS, ext4, XFS and btrfs), every byte is checksummed, and stores can be encrypted at rest.

The same store opens from Rust (`varvo-core`), Python (`varvo`, with an MCP server) and Node.js (`varvo`). The on-disk format is a draft (v0.1) and may change between versions. Apache-2.0.

```bash
npm install varvo
```

Native files ship for macOS (arm64, x64) and Linux (x64, arm64, glibc 2.17 and newer); Node.js 18 or later, with TypeScript types.


Varvo doesn't embed text. Give it vectors from your embedding model: the same model, and the same number of dimensions, every time.

```js
const { Store } = require('varvo')

const store = Store.create('/tmp/my-store', 'bge-small-en-v1.5', 384)
const id = store.write('Maya lives in Lisbon', embed('Maya lives in Lisbon'), { keep: ['Lisbon'], entities: ['Maya'] })
store.flush()                                   // durable from here
for (const hit of store.recall('where does Maya live', embed('where does Maya live'), 3)) {
  console.log(hit.text, hit.score.toFixed(3), hit.trust)
}
await store.sleep(summarize)                    // maintenance off the main thread; summarize may be async
store.close()
```
In TypeScript, `import { Store, type Hit } from 'varvo'`.
