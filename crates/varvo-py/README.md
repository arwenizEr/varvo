# varvo

Disk-native memory for AI agents. One folder on an ordinary filesystem replaces the vector database, cache, summarizer and state store an agent usually needs: memories live in cluster folders chosen by meaning, fade into shorter gists as they go unused (the old versions archived, never lost), and recall reads through the operating system's page cache. Writes are crash-safe (kill -9 tested on APFS, ext4, XFS and btrfs), every byte is checksummed, and stores can be encrypted at rest.

The same store opens from Rust (`varvo-core`), Python (`varvo`, with an MCP server) and Node.js (`varvo`). The on-disk format is a draft (v0.1) and may change between versions. Apache-2.0.

```bash
pip install "varvo[mcp]"   # varvo.Memory and the MCP server, which embed text locally with fastembed
pip install varvo          # only varvo.Store, with embeddings you make yourself
```

```python
import varvo, tempfile

memory = varvo.Memory.open(tempfile.mkdtemp() + "/memory")
memory.remember("Maya lives in Lisbon", key="Maya | city")
memory.remember("Maya moved to Porto", key="Maya | home city")   # the same fact: replaced, Lisbon archived
print(memory.recall("where does Maya live", k=1)[0]["text"])     # Maya moved to Porto
memory.close()
```

As an MCP server for Claude Code or any MCP client (Python 3.10 or later), with seventeen memory tools (`remember`, `recall`, `facts`, `context`, `forget`, `sleep` and more):

```bash
claude mcp add varvo -- varvo-mcp --store ~/.varvo/memory
```
