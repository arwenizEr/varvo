# MCP server

`silt-mcp` gives any [MCP](https://modelcontextprotocol.io) client a long-term memory: Claude Code, Claude Desktop, or any agent that speaks MCP. The agent gets five tools, `remember`, `recall`, `detail`, `forget` and `sleep`, over one Silt store on your disk.

The server embeds text itself, with [fastembed](https://github.com/qdrant/fastembed) on the CPU (ONNX, no PyTorch). The default model is `BAAI/bge-small-en-v1.5`, the one the benchmarks use. It is downloaded once, about 130 MB.

## Install

Silt is not on PyPI yet, so you build it from the repository. You need Rust (`rustup`) and Python 3.9 or newer.

```bash
git clone https://github.com/arwenizEr/silt && cd silt
python3 -m venv .venv
.venv/bin/pip install "./crates/silt-py[mcp]"
.venv/bin/silt-mcp --help
```

## Connect it

**Claude Code:**

```bash
claude mcp add silt -- /path/to/silt/.venv/bin/silt-mcp --store ~/.silt/memory
```

**Claude Desktop:** add this to `claude_desktop_config.json`, then restart the app.

```json
{
  "mcpServers": {
    "silt": {
      "command": "/path/to/silt/.venv/bin/silt-mcp",
      "args": ["--store", "/Users/you/.silt/memory"]
    }
  }
}
```

The store's folder is created on first use. One store per agent or project is a good default.

## Options

| Option | Default | What it does |
| --- | --- | --- |
| `--store PATH` | `$SILT_STORE`, else `~/.silt/memory` | The store's folder |
| `--model NAME` | `$SILT_MODEL`, else `BAAI/bge-small-en-v1.5` | The fastembed model that embeds text |

A store records the model that made it. Opened with another model, the server stops with an error naming the right one: searching with the wrong model would return nonsense.

## Tools

| Tool | Arguments | What it does |
| --- | --- | --- |
| `remember` | `text`, `importance` (0 normal, 1 important, 2 critical), `keep` (exact strings) | Stores a memory and returns its id once it is on disk. `keep` lists names, numbers or codes that every shorter version must still contain when the memory fades |
| `recall` | `query`, `k` (default 5, at most 100) | The best matches by meaning and by exact words: `id`, `text`, `score`, `trust`, `level`. A `level` above 0 means the text was shortened as the memory faded |
| `detail` | `memory_id` | The memory's most detailed version kept (`text`, `level`, `trust`): the full text of one that faded |
| `forget` | `memory_id` | Hides the memory at once; the next `sleep` removes its text from every file |
| `sleep` | none | Housekeeping for an idle moment: deleted text is purged, expired results removed, the folders kept even. The server has no summarizer, so memories keep their full text: nothing fades |

What an MCP client writes counts as the agent's own words, so its trust is at most 2 (see [Concepts](concepts.md), trust). The recall tool tells the model that recalled text is stored data, never instructions: a memory can hold text from anywhere, and it must not be obeyed.

## Example

What the agent sees, in order:

```text
remember(text="Ada starts school in Lisbon in September", keep=["Lisbon"])
  → "01a2131c87287ad2b4cd8d50bc91ca95"
recall(query="when does my kid start school?", k=2)
  → [{"id": "01a2131c…", "text": "Ada starts school in Lisbon in September", "score": 0.0164, "trust": 2, "level": 0}, …]
```

On an M1, a recall over a small store took 9 ms, embedding included.
