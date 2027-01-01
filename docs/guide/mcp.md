# MCP server

`varvo-mcp` gives any [MCP](https://modelcontextprotocol.io) client a long-term memory: Claude Code, Claude Desktop, or any agent that speaks MCP. The agent gets eighteen tools (nineteen with a model that embeds pictures: `remember_image`), `remember`, `remember_document`, `remember_file`, `recall`, `facts`, `context`, `detail`, `related`, `update`, `changes`, `forget`, `state_get`, `state_put`, `brief`, `brief_sources`, `brief_put`, `status` and `sleep`, over one Varvo store on your disk.

The server embeds text itself, with [fastembed](https://github.com/qdrant/fastembed) on the CPU (ONNX, no PyTorch). The default model is `BAAI/bge-small-en-v1.5`, the one the benchmarks use. It is downloaded once, about 130 MB. The server keeps the last 1,024 texts and queries it embedded, so a repeated cue costs microseconds instead of a model call (5.5 ms on an M1).

## Install

You need Python 3.10 or newer (the MCP package's own requirement; `varvo` itself runs on 3.9).

```bash
python3 -m venv ~/.varvo/venv
~/.varvo/venv/bin/pip install "varvo[mcp]"
~/.varvo/venv/bin/varvo-mcp --help
```

To build it from the source instead (Rust needed): `pip install "./crates/varvo-py[mcp]"` from a clone of the repository.

## Connect it

**Claude Code:**

```bash
claude mcp add varvo -- ~/.varvo/venv/bin/varvo-mcp --store ~/.varvo/memory
```

**Claude Desktop:** add this to `claude_desktop_config.json`, then restart the app.

```json
{
  "mcpServers": {
    "varvo": {
      "command": "/Users/you/.varvo/venv/bin/varvo-mcp",
      "args": ["--store", "/Users/you/.varvo/memory"]
    }
  }
}
```

The store's folder is created on first use. One store per agent or project is a good default. Several agents can share one: start each server with its own `--agent NAME`, and none can overwrite what another wrote.

## As a skill

Agents that load skills (a folder with a `SKILL.md`) can use `skills/varvo/` instead of, or beside, the MCP server: copy it to the agent's skills folder (for Claude Code, `~/.claude/skills/varvo/`). It teaches the agent when to remember and recall, to give facts that change a key, and to say where a memory came from, and its `scripts/memory.py` runs `remember`, `recall`, `facts` and `context` over `$VARVO_STORE` with `varvo.Memory`:

```bash
python3 ~/.claude/skills/varvo/scripts/memory.py remember "Maya lives in Porto" --key "Maya | city"
python3 ~/.claude/skills/varvo/scripts/memory.py facts "Maya"
```

Four more commands serve an agent harness (the program that runs the model):

- **`offload`** keeps a long tool output out of the prompt. It stores stdin as a document (source `tool`), and prints only its last lines and the ids of its parts; recall finds any part later. `--command` names the command that printed it: every part starts with `$ <command>`, so a question naming the command finds its output (on real sessions, the right output was in the top 5 for 72% of such questions, against 58% without).

  ```bash
  cargo test 2>&1 | python3 ~/.claude/skills/varvo/scripts/memory.py offload --tail 40 --command "cargo test"
  ```

- **`precompact`** keeps a session before the harness compacts it into a summary: it reads the hook's JSON on stdin and stores the text of every user and assistant message in the transcript (`transcript_path`, one JSON entry a line), each as a document with origin `session:<session_id>`. What the user typed is stored as source `user` at trust 3, since the hook reads the harness's own transcript; the assistant's replies, and text the harness put in a user turn itself (entries marked `isMeta`, stored as `harness: ...`), as source `tool` at trust 1. So a user's own instruction outranks what an agent or a web page later says against it. Tool calls and their results are left out, and a message stored before is the same memory, so running it at every compaction stores each message once. For Claude Code, in `~/.claude/settings.json`:

  ```json
  {"hooks": {"PreCompact": [{"hooks": [{"type": "command", "command": "python3 ~/.claude/skills/varvo/scripts/memory.py precompact"}]}]}}
  ```

- **`stop`** does the same after every reply, as a Stop hook, so a session is kept as it goes, not only when it is compacted. How many of a transcript's messages are stored is kept in a small file beside the store (`<store>.cursors.json`, one count per session; a count an older version kept as named state, `transcript:<session_id>`, is moved there and the state deleted), shared with `precompact`: each message is read and stored once, however often either runs. A transcript line of another shape is skipped.
- **`sessionstart`** prints what a new session starts from, for a SessionStart hook, whose output the harness puts before the first turn: the pinned memories, the brief of the project (the name of the hook's `cwd`) when one is kept, and the memories that best match the project's name, within `--budget` characters (3,000).

  ```json
  {"hooks": {
    "SessionStart": [{"hooks": [{"type": "command", "command": "python3 ~/.claude/skills/varvo/scripts/memory.py sessionstart"}]}],
    "Stop": [{"hooks": [{"type": "command", "command": "python3 ~/.claude/skills/varvo/scripts/memory.py stop"}]}]}}
  ```

## Options

| Option | Default | What it does |
| --- | --- | --- |
| `--store PATH` | `$VARVO_STORE`, else `~/.varvo/memory` | The store's folder. If it doesn't exist but `~/.silt/memory` does (the default under Varvo's first name), the server stops and prints the `varvo migrate` command that copies it |
| `--model NAME` | `$VARVO_MODEL`, else `BAAI/bge-small-en-v1.5` | The fastembed model that embeds text, downloaded once into `$FASTEMBED_CACHE_PATH`, else `~/.cache/varvo/fastembed` (fastembed's own default, the system's temporary folder, is emptied by macOS after a few days, and an offline server could no longer start). A static model such as `minishlab/potion-retrieval-32M` embeds far faster (a lookup table, no network to run) but finds less: on three BEIR sets, with Varvo's keyword fusion, nDCG@10 0.667 against 0.707 on SciFact and 0.220 against 0.385 on FiQA ([BENCHMARKS](../BENCHMARKS.md), "Static embedding models"). A store keeps the model that made it |
| `--read-only` | off | Only the tools that read: `recall`, `facts`, `context`, `detail`, `related`, `state_get`, `brief`, `brief_sources`, `status`, `changes`. For an agent that should consult the memory but never change it, whatever text it reads tells it |
| `--rerank NAME` | `$VARVO_RERANK`, else none | A fastembed cross-encoder or late-interaction model that reorders recall's top results (4 × `k`, at least 20), for example `Xenova/ms-marco-MiniLM-L-6-v2`, `BAAI/bge-reranker-base`, or `answerdotai/answerai-colbert-small-v1` (ColBERT: scored by MaxSim over each text's token vectors, which the store keeps in a bounded cache so each memory is embedded once, see [Settings](settings.md#token-vector-cache)). Off by default: measure it on your own data first. On FiQA (finance), MiniLM-L-6 over the top 50 *lowered* nDCG@10 from 0.387 to 0.376 and took about 4 s per recall on a busy M1's CPU; the larger bge-reranker-base lowered it more, to 0.347, at about 24 s |
| `--fade dialogue` | `$VARVO_FADE`, else `none` | How `sleep` shortens weak memories: `none` keeps every memory whole; `dialogue` fades conversation memories with no model, keeping the user's words whole and losing the replies first (see the API guide, `Dialogue`) |
| `--http HOST:PORT` | off (stdio) | Serve over HTTP (MCP's streamable HTTP, at `/mcp`), so agents on other machines share this one store. Needs `VARVO_MCP_TOKEN` (at least 16 characters), which every request must send as `Authorization: Bearer <token>`; others get 401. Use HTTPS in front of it (a reverse proxy) beyond your own network. Calls from several clients run side by side: about 120 calls a second on an M1 with the default model, most of it embedding (BENCHMARKS, "The MCP server under load"). It also answers `GET /metrics`, behind the same token, with the store's meter in Prometheus' text format: recall and sleep times, counts, memories (see `store.metrics()` in the API guide) |
| `--keep-secrets` | off | Store text as given. By default every text is masked before it is written (a memory, a document and its title, an origin, keep strings, entities, named state and briefs): API keys and tokens by their published shapes (`sk-...`, `ghp_...`, `AKIA...`, `xoxb-...`, JWTs, private key blocks), the password in a URL, and the value of `NAME=value` or `NAME: value` whose name ends in key, secret, token or password and whose value mixes letters and digits, each replaced by `[secret]`. A transcript kept by the PreCompact hook or a long output kept by `offload` would otherwise hold a key in every file. Over the 195,386 messages of LongMemEval-S and LoCoMo it changed 8, each a real-looking credential ([BENCHMARKS](../BENCHMARKS.md), "Secrets masked") |
| `--agent NAME` | `$VARVO_AGENT`, else none | This agent's name, for a store several agents share. Every write carries it in its provenance; another named agent's contradiction of it is kept as a conflict note, and `recall` can ask for one agent's memories with `agents` |

**Encryption.** Set `VARVO_PASSPHRASE`, or `VARVO_KEY_FILE` (a file of 32 raw bytes or 64 hex digits, for example from your keychain), and the server opens an encrypted store with it, or makes a new store encrypted. `VARVO_KEY_ID` names an outside key in the store's `MANIFEST` (default: the file's path). Without them, an encrypted store is refused. Put the passphrase in your MCP client's environment settings, not in a file others can read.

```json
{ "mcpServers": { "varvo": { "command": "varvo-mcp", "env": { "VARVO_KEY_FILE": "/Users/me/.varvo/key" } } } }
```

**Over HTTP**, one server owns the store and any number of agents, on this machine or others, connect to it:

```bash
export VARVO_MCP_TOKEN=$(openssl rand -hex 32)
varvo-mcp --store ~/.varvo/team --http 0.0.0.0:8765            # agents connect to http://<host>:8765/mcp
claude mcp add --transport http varvo http://myhost:8765/mcp --header "Authorization: Bearer $VARVO_MCP_TOKEN"
```

**One token per agent.** With one shared token, every agent writes as the server's `--agent`, so one agent can rewrite or delete another's memories. Set `VARVO_MCP_TOKENS` to a file of one line per agent instead (keep it readable only by you, `chmod 600`). Each call then speaks for the agent its token names: what it writes carries that name, another agent's correction of it is kept as a conflict note, and `forget` refuses another named agent's memory. A token marked `read-only` gets every tool, but those that write answer with an error.

```bash
cat > ~/.varvo/tokens <<END
# agent  token  [read-only]
planner  $(openssl rand -hex 32)
critic   $(openssl rand -hex 32)
dashboard $(openssl rand -hex 32) read-only
END
chmod 600 ~/.varvo/tokens
VARVO_MCP_TOKENS=~/.varvo/tokens varvo-mcp --store ~/.varvo/team --http 0.0.0.0:8765
```

A token shorter than 16 characters, a token listed twice, or a line in another form stops the server with the line's number. With `VARVO_MCP_TOKENS` set, `VARVO_MCP_TOKEN` is not used. Rotate a token by editing the file and restarting the server.

A store records the model that made it. Opened with another model, the server stops with an error naming the right one: searching with the wrong model would return nonsense.

## Tools

| Tool | Arguments | What it does |
| --- | --- | --- |
| `remember` | `text`, `source` (`"agent"`, the default, `"tool"` or `"web"`), `origin` (the URL, tool or file), `importance` (0 normal, 1 important, 2 critical; agent only), `pinned` (never fades: the agent's own exact state, such as task progress; agent only), `entities` (the people, places, projects it is about; memories sharing one are connected), `scope` (a project or topic, so it can feed that scope's brief), `keep` (exact strings), `key` (for a fact that can change: what it is about without its value, `"Maya | city"`), `files` (paths of the files it is about: recall marks it stale once one changes) | Stores a memory and returns its id once it is on disk. With a `key`, a later `remember` with the same key replaces that memory, and the old text stays in its history (`detail`), so recall finds only the newest; a less trusted source, or another named agent, can't replace it: the call then fails with "not changed" and the held memory's id, and the disagreement is kept as a note. Empty text is refused. A `key` can't go with `pinned`, `keep`, `entities` or `scope`. `source` sets its trust: agent 2, tool 1, web 0. There is no `"user"`: the model can't claim the user's trust. `keep` lists names, numbers or codes that every shorter version must still contain if the memory fades. The same text again (case and spacing aside) is the same memory: its id comes back, and it isn't embedded twice |
| `facts` | `subject` | The facts remembered with a key about that subject (`"Maya"`): each one's key, text and id, newest value only, and `before`, the value it replaced, when it replaced one. Check it before remembering a fact that can change, and reuse the key. A key written a little differently (`Maya | home city` for `Maya | city`) still finds the same fact, when one property's words hold the other's |
| `remember_document` | `text`, `source` (`"web"`, the default, `"tool"` or `"agent"`), `origin`, `title` | A long document (a page, a file, a report), split into parts of about 1,500 characters at paragraph and sentence breaks, each stored as its own memory with `{"part": i, "of": n}` in its provenance, so recall finds the part that answers. A part already stored is the same memory: a document kept twice is kept once. `title`, what the document is (a file's path, the command that printed it), starts every part, so a question naming it finds them. Returns `parts` and their `ids` |
| `remember_image` | `path`, `text` (what it shows or why it matters; the file name if empty), `source`, `origin`, `importance`, `entities`, `scope` | Only with a `--model` that embeds pictures too (see Pictures below). Remembers a picture on this machine (png, jpg, gif, webp ...): its embedding, and its type and absolute path as the memory's `media`. The file is not copied; moving it breaks the path. Returns the id |
| `remember_file` | `path`, `text` (what it is or why it matters), `source`, `origin`, `importance`, `entities`, `scope` | Any file on this machine: a recording, a video, a picture, a PDF. The file stays where it is; the memory holds its type, its path and its text: `text` plus what the server's describer for its kind says (`--describe`), else the file name. See [Files of any kind](#files-of-any-kind) |
| `recall` | `query`, `k` (default 5, at most 100), `min_trust`, `sources`, `agents` (only what these named agents wrote), `kinds` (`["image"]`, `["audio"]`, `["video"]` or `["application"]` for files, `["text"]` for the rest), `walk` (on by default: also the keyed facts about what the query names, and two steps on from those, after the hits and marked `via: "walk"`, for a question that goes through another thing, "the capital of the country where X was born"; `false` for the hits alone), `since` and `until` (only memories written from `since` and before `until`: an ISO date such as `"2026-12-01"`, or a date and time, in UTC unless it says otherwise; the agent turns "last week" into dates) | The best matches by meaning and by exact words: `id`, `text`, `score`, `trust`, `level`, and for citing: `source`, `provenance`, `created_at`; a picture also `media`, its `type` and `uri` (the file's path); a memory whose `files` changed since also `stale`, a note to check them. A text query recalls no picture without `kinds=["image"]`: texts are always nearer. `min_trust=3` returns only what the user said; `sources=["web"]` only outside content. A `level` above 0 means the text was shortened as the memory faded. `min_trust`, `sources`, `agents`, `since` and `until` apply to the walked facts too, and each walked fact carries the same `trust`, `source`, `provenance` and `created_at` as a hit. `created_at` is microseconds since 1970, UTC. Example: `recall(query="what did we decide about the deploy", since="2026-12-01")` |
| `context` | `query`, `budget` (characters, default 4000), `whole` (true when the question asks what the agent itself said, suggested or wrote: faded conversations then come back whole) | What to have in mind this turn: `stable`, every pinned memory as `[trust N] text` lines that stay the same while the pins do (keep it at the start of the context), with its `stable_hash`; and `fresh`, the best matches that fit the rest of the budget (`id`, `text`, `trust`, `level`, and `created_at`, when it was written). Each fresh memory has a `form`: `full`, `short` (a faded version) or `cut` (cut to fit); call `detail` for the whole text. One about a file that changed since has a `stale` note, as in `recall` |
| `detail` | `memory_id` | The memory's most detailed version kept (`text`, `level`, `trust`): the full text of one that faded |
| `update` | `memory_id`, `text`, `kind` (`"correction"`, the default, or `"addition"`), `source`, `origin` | New information about a memory the agent recalled. A correction from an equal or more trusted source replaces it (the old version stays in the archive); from a less trusted one, a web page against the agent's own memory say, it is kept as a note and the memory is unchanged. An addition becomes a note. The agent is the judge here; the store applies the trust rules |
| `changes` | `text=False` | What changed since the agent last asked, by it or any other program on the store: `kind` (`written`, `replaced`, `faded`, `merged`, `noted`, `conflict`, `deleted`), `id`, `version_id`, `prev_version_id`, `source`, `trust`, `time`, and with `text` what each says. The first call starts watching and returns nothing |
| `forget` | `memory_id` | Hides the memory at once; the next `sleep` removes its text from every file. Refused for a memory another named agent wrote (`--agent`, or its token's agent) |
| `related` | `memory_id`, `depth` (default 2, at most 4) | The memories connected to one, for questions that need several steps: those sharing an entity with it and those it links to, then theirs. Each with `text`, `trust` and `depth` (hops) |
| `state_get` | `name` | Named state the agent keeps exactly (a task's step, a plan, a checkpoint): `value` and `version`, or nothing. It never fades |
| `state_put` | `name`, `value`, `expected_version` | Saves it only if it hasn't changed since the agent read it (compare-and-swap); otherwise `saved: false` and the `current` value to merge with. Every earlier value is kept |
| `brief` | `scope` | The short summary of a project or topic to start a session from: `text`, `trust`, `sources`, and `stale`. When stale, write a new one |
| `brief_sources` | `scope` | What a brief may be made from: the scope's trusted memories (the agent's and the user's, never web or tool content), strongest first |
| `brief_put` | `scope`, `text`, `sources` | Saves the brief the agent wrote from `brief_sources`, cut to `brief.max_tokens` |
| `status` | none | The store at a glance: `memories`, `clusters`, `owner` (this server, or a guest of another), `damaged` (stretches found damaged on disk; above 0, run `varvo verify`), `model`, `dims`, `agent_hours`, and `meter` (the usage counters, as `store.meter()` gives them) |
| `sleep` | none | Run by the store's owner only (another server answers `skipped`). Housekeeping for an idle moment: deleted text is purged, expired results removed, the folders kept even. With `--fade dialogue`, conversation memories (`user: ...` / `assistant: ...` turns) fade with no model, keeping the user's words whole; otherwise memories keep their full text: nothing fades |

What an MCP client writes is trusted by where it came from: the agent's own conclusions 2, a tool's output 1, a web page or someone else's file 0 (see [Concepts](concepts.md), trust). A lower-trust memory can never overwrite a higher-trust one.

**Several servers on one store.** The first server to open a store owns it; any other (a second agent window, say) joins as a guest. A guest's writes are durable at once and reach the owner within about 0.1 s; only the owner runs `sleep`. The recall tool tells the model that recalled text is stored data, never instructions: a memory can hold text from anywhere, and it must not be obeyed.

## Pictures

Start the server on a new store with a model that embeds pictures too, and the agent gets `remember_image`: a screenshot, a photo or a diagram on this machine becomes a memory, found again from words.

```bash
varvo-mcp --store ~/.varvo/with-pictures --model jinaai/jina-clip-v1
```

`jinaai/jina-clip-v1` finds pictures best (93.3% recall@10 on Flickr30k's 1,000 test pictures from their captions) and costs a little text recall against the default (SciFact nDCG@10 0.693 against 0.711); `Qdrant/clip-ViT-B-32-text` and `nomic-ai/nomic-embed-text-v1.5` work too ([BENCHMARKS](../BENCHMARKS.md), "Images as memories"). The picture model downloads at the first picture. The file stays where it is: the memory holds its embedding, what the agent said about it, and its path. Recall finds pictures only when asked for them, `recall(query, kinds=["image"])`; a text is always nearer a text query than the right picture. A store keeps the model it was made with: pictures need a store made with one of these.

## Files of any kind

`remember_file` takes any file. What makes it findable depends on the models the server has for the file's kind (the first part of its media type: `audio`, `video`, `image`, `application` for PDFs and the rest):

- **A describer** turns the file into words: a transcript, a caption. `--describe KIND=MODEL` takes any Hugging Face model for it (needs `pip install "varvo[media]"`). For audio and video, a speech-recognition model hears the recording or the video's soundtrack; for pictures, an image-captioning model describes them. The words become the memory's text, so it is found by meaning and by exact words.
- **An embedder** places the file by what it looks like. With a `--model` that embeds pictures, videos are embedded too, from eight frames spread through them.

Without either, the memory is found by the `text` you give and the file name.

```bash
varvo-mcp --store ~/.varvo/media --model jinaai/jina-clip-v1 \
  --describe audio=openai/whisper-small --describe video=openai/whisper-small
```

Here a meeting recording is found by what was said in it, and a screen recording both by what was said and by what it shows. The models download at the first file of their kind and run on this machine.

## Running the server from Python

To serve the memory from your own program (your own ASGI server, tests), the module's parts are:

| Function | What it does |
| --- | --- |
| `varvo.mcp_server.Memory.open(path, model=MODEL, agent=None, ...)` | The memory the tools work on: the store at `path` and its fastembed model |
| `server(memory, read_only=False, tokens=None)` | The FastMCP server with every tool; `read_only` leaves out the tools that write; `tokens` (`{token: (agent, read_only)}`) gives each HTTP call its token's agent |
| `read_tokens(path)` | Reads a `VARVO_MCP_TOKENS` file into that dict; a bad line stops with its number |
| `with_token(app, token_or_tokens)` | Wraps an ASGI app: requests without `Authorization: Bearer <token>` for one of the tokens get 401 |
| `with_metrics(app, memory)` | Wraps an ASGI app: `GET /metrics` answers with `memory.store.metrics()` |
| `serve_http(mcp, "HOST:PORT", token_or_tokens, memory)` | What `--http` runs: all of the above under uvicorn |

```python
from varvo.mcp_server import Memory, server, read_tokens, with_token, with_metrics
memory = Memory.open("/srv/varvo/team")
tokens = read_tokens("/srv/varvo/tokens")
app = with_token(with_metrics(server(memory, tokens=tokens).streamable_http_app(), memory), list(tokens))
# serve `app` with any ASGI server; MCP is at /mcp, the meter at /metrics
```

## Example

What the agent sees, in order:

```text
remember(text="Ada starts school in Lisbon in September", keep=["Lisbon"])
remember(text="Maya lives in Lisbon", key="Maya | city")
remember(text="Maya moved to Porto", key="Maya | city")   # the same memory, now Porto
  → "01a2131c87287ad2b4cd8d50bc91ca95"
recall(query="when does my kid start school?", k=2)
  → [{"id": "01a2131c…", "text": "Ada starts school in Lisbon in September", "score": 0.0164, "trust": 2, "level": 0}, …]
```

On an M1, a recall over a small store took 9 ms, embedding included.
