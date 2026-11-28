# Quickstart

## 1. Build

You need Rust (developed on 1.100) and, on Linux or macOS, nothing else.

```bash
git clone https://github.com/arwenizEr/silt
cd silt
cargo build --release
cargo test
```

## 2. Store a memory and find it again (Rust)

Add `silt-core` as a path dependency, then:

```rust
use silt_core::{Manifest, NewMemory, RecallOpts, Store};

fn main() -> Result<(), silt_core::Error> {
    let dir = std::env::temp_dir().join("silt-quickstart");
    let _ = std::fs::remove_dir_all(&dir);

    // A store is a folder. The manifest records which embedding model places the memories.
    let manifest = Manifest::new("bge-small-en-v1.5", 384, silt_core::format::new_id(), 0);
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

Output:

```
The user prefers tea (trust 3)
```

## 3. The same in Python

The Python module `silt_memory` is built from `crates/silt-py`. Install it from a wheel, which needs no Rust (`crates/silt-py/build-wheels.sh` builds them, for macOS on Intel and Apple silicon and for Linux on x86_64 and aarch64, Python 3.9 and later), or from the source with Rust installed:

```bash
pip install target/wheels/silt_memory-0.1.0-cp39-abi3-*.whl   # the wheel for your platform
pip install ./crates/silt-py                                  # or build from the source
```

Setup for the benchmarks: [`bench/README.md`](../../bench/README.md).

The simplest way in is `Memory`: it embeds text itself, with fastembed on the CPU (the model is downloaded once), so you pass words, not vectors. It has the MCP server's tools as methods.

```python
import silt_memory, tempfile

memory = silt_memory.Memory.open(tempfile.mkdtemp() + "/memory")
memory.remember("Maya lives in Lisbon", key="Maya | city")
memory.remember("Maya moved to Porto", key="Maya | home city")   # the same fact: replaced, Lisbon archived
print(memory.recall("where does Maya live", k=1)[0]["text"])     # Maya moved to Porto
memory.close()
```

`Store`, below, is the layer under it: you bring the embeddings, and every setting and lookup is there.

```python
import silt_memory, tempfile

store = silt_memory.Store.create(tempfile.mkdtemp() + "/store", "bge-small-en-v1.5", 4)
store.write("The user prefers tea", [1.0, 0.0, 0.0, 0.0], provenance='{"origin": "chat"}')
store.flush()                                       # waits until every write is on disk
hits = store.recall("what does the user drink?", [1.0, 0.1, 0.0, 0.0], k=1)
memory_id, text, score, similarity, trust, level = hits[0]
print(text, trust)                                  # The user prefers tea 3
store.close()
```

## 4. Next steps

- How memories fade, merge and stay safe: [Concepts](concepts.md).
- Everything you can call: [API](api.md).
- Tuning the store: [Settings](settings.md).
