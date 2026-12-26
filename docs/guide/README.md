# Varvo user guide

Varvo is a memory library for AI agents. It stores what an agent learns in ordinary files, finds it again by meaning and by exact words, lets old details fade into short summaries, and never loses anything without saying so.

| Page | What it covers |
| --- | --- |
| [Quickstart](quickstart.md) | Build Varvo, store a memory, find it again (Rust and Python) |
| [Concepts](concepts.md) | Memories, versions, trust, clusters, recall, sleep, the agent clock, crash safety |
| [API](api.md) | Every public type and function, with examples, and every error |
| [Node.js and TypeScript](node.md) | `varvo-node`: Varvo as a native Node module, with TypeScript types |
| [C and other languages](c.md) | `varvo-ffi`: a C ABI for C, C++, Go, Swift, Zig and anything else with a C interface |
| [Recipes](recipes.md) | Whole programs: answers with sources and filters, the answer cache in a chat loop, agents sharing a store |
| [Agent frameworks](frameworks.md) | Varvo as a LangChain or LlamaIndex vector store and chat history |
| [MCP server](mcp.md) | `varvo-mcp`: Varvo as a memory tool for Claude Code, Claude Desktop or any MCP agent |
| [Command line](cli.md) | The commands you can run: build, tests, crash tests, benchmarks |
| [Running a store](operations.md) | Backups, moving, disk and RAM use, upgrades, deleting for good, checking and repairing |
| [Troubleshooting](troubleshooting.md) | Every error, what it means, and what to do |
| [Settings](settings.md) | Every setting in a store's `MANIFEST`, its default, and when to change it |

Varvo is in early development. The file format is a draft and will change between versions.
