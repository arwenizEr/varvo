# Recipes

Whole programs for common jobs, in Python with `varvo.Memory`, which embeds text itself (the first run downloads its model). Each one runs as it is and prints what its comments say.

## Answers with sources, and filters on what may be used

Keep a web page as parts with `remember_document`, and your agent's own notes with `remember`. Every hit says where it came from (`source`, `provenance`), so an answer can cite it, and `min_trust` or `sources` keeps text you don't want out of the answer. Web text is written at trust 0 and the agent's notes at 2.

```python
import varvo, tempfile

memory = varvo.Memory.open(tempfile.mkdtemp() + "/memory")
page = "Lisbon is the capital of Portugal.\n\nPorto is known for its port wine and its bridges."
memory.remember_document(page, source="web", origin="https://example.org/portugal", title="Portugal guide")
memory.remember("The user's favourite city is Porto")          # the agent's own note: trust 2

hits = memory.recall("which city does the user like?", k=1, min_trust=2, walk=False)  # no web text
print(hits[0]["text"], hits[0]["source"])          # The user's favourite city is Porto agent
hits = memory.recall("what is Porto known for?", k=1, sources=["web"], walk=False)
print(hits[0]["provenance"])                       # {"origin": "https://example.org/portugal", "source": "web", "part": 1, "of": 1}
memory.close()
```

## The answer cache in a chat loop

Pay for an answer once. The cache gives an answer back only while the memories it was made from are unchanged and are still exactly what recall finds for the question, so an update to one of them, or a new memory that matters, asks the model again. `memory.query` embeds a question as recall does.

```python
import varvo, tempfile

memory = varvo.Memory.open(tempfile.mkdtemp() + "/memory")
fact = memory.remember("The deploy runs every Friday at 18:00")

def llm(question, context):  # stands in for your model call
    return "Fridays at 18:00"

def ask(question):
    ids = [h["id"] for h in memory.recall(question, k=3, walk=False)]
    cached = memory.store.answer_get(question, "my-model", ids)
    if cached is not None:
        return cached, "cached"
    answer = llm(question, memory.context(question))
    memory.store.answer_put(question, "my-model", answer, memory.query(question), ids)
    return answer, "asked"

print(*ask("When does the deploy run?"))           # Fridays at 18:00 asked
print(*ask("When does the deploy run?"))           # Fridays at 18:00 cached
memory.update(fact, "The deploy runs every Monday at 09:00")
print(ask("When does the deploy run?")[1])         # asked
memory.close()
```

## Several agents sharing one store

Give each agent its own name. Another named agent's contradiction doesn't overwrite what an agent wrote: it is kept as a note on the memory, and recall can keep only one agent's memories with `agents`. With the MCP server, start each one with its own `--agent NAME` ([MCP server](mcp.md)).

```python
import varvo, tempfile

path = tempfile.mkdtemp() + "/team"
planner = varvo.Memory.open(path, agent="planner")
plan = planner.remember("Ship the release on Thursday")
planner.close()

coder = varvo.Memory.open(path, agent="coder")
print(coder.update(plan, "Ship the release on Friday"))   # not changed: a more trusted source, or another named agent, wrote the memory; the disagreement is kept as a note on it
print(coder.recall("when do we ship?", k=1, agents=["planner"], walk=False)[0]["text"])  # Ship the release on Thursday
coder.close()
```

## Behind LangChain or LlamaIndex

See [Agent frameworks](frameworks.md): Varvo as a vector store and as chat history in both.
