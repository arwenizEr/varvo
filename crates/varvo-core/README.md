# varvo-core

Disk-native memory for AI agents. One folder on an ordinary filesystem replaces the vector database, cache, summarizer and state store an agent usually needs: memories live in cluster folders chosen by meaning, fade into shorter gists as they go unused (the old versions archived, never lost), and recall reads through the operating system's page cache. Writes are crash-safe (kill -9 tested on APFS, ext4, XFS and btrfs), every byte is checksummed, and stores can be encrypted at rest.

The same store opens from Rust (`varvo-core`), Python (`varvo`, with an MCP server) and Node.js (`varvo`). The on-disk format is a draft (v0.1) and may change between versions. Apache-2.0.

```bash
cargo add varvo-core
```

Embeddings come from your model; Varvo stores, places and recalls them.

```rust
use varvo_core::{Manifest, NewMemory, RecallOpts, Store};

fn main() -> Result<(), varvo_core::Error> {
    let dir = std::env::temp_dir().join("varvo-quickstart");
    let _ = std::fs::remove_dir_all(&dir);

    // A store is a folder. The manifest records which embedding model places the memories.
    let manifest = Manifest::new("bge-small-en-v1.5", 384, varvo_core::format::new_id(), 0);
    let store = Store::create(&dir, &manifest)?;

    // Embeddings come from your model; here a stand-in vector.
    let embedding = vec![0.1f32; 384];
    let memory = NewMemory {
        text: "The user prefers tea".into(),
        embedding: embedding.clone(),
        trust: 3,                                   // the user's own words
        provenance: r#"{"origin":"chat"}"#.into(), // where it came from (required)
        ..Default::default()
    };
    let (id, durable) = store.write(&memory)?;
    durable.wait()?;                                // returns once it is safely on disk

    let hits = store.recall("what does the user drink?", &embedding, RecallOpts { k: 5, probe: None, meaning_weight: None })?;
    assert_eq!(hits[0].memory_id, id);
    println!("{} (trust {})", hits[0].text, hits[0].trust);

    store.close()?;
    Ok(())
}
```
