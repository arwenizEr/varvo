# Benchmarks

`fsync` runs with the system Python. The retrieval benchmarks need a virtual env with the Python binding:

```bash
brew install uv
uv venv --python 3.12 bench/.venv
VIRTUAL_ENV=bench/.venv uv pip install maturin numpy sentence-transformers nltk ijson pyarrow
(cd crates/varvo-py && VIRTUAL_ENV=../../bench/.venv ../../bench/.venv/bin/maturin develop --release)

python3 bench/run.py fsync 5
python3 bench/run.py writes 5
python3 bench/run.py ram 500000   # RAM held after opening a store, and its peak while opening
python3 bench/run.py deletion     # deleted secrets are in no file and no lookup afterwards
python3 bench/run.py poison       # attacks from web, tools, other agents and guests change no trusted fact
bench/.venv/bin/python bench/run.py recall
sudo -v && bench/.venv/bin/python bench/run.py recall --cold   # cold page cache too; sudo must be in the same shell
bench/.venv/bin/python bench/run.py recall --cold-image   # cold open and recall without sudo: the store on a disk image, remounted before each query
bench/.venv/bin/python bench/run.py locomo
bench/.venv/bin/python bench/run.py demo       # the dashboard in bench/demo/, from the recorded run; `demo live` asks the model again
bench/.venv/bin/python bench/run.py all        # every free benchmark in order (hours: lme_m and domains embed for most of it); a failure doesn't stop the rest
bench/.venv/bin/python bench/run.py all --paid # also longmemeval and locomo_qa, which ask the local model for hours (VARVO_LLM)
bench/.venv/bin/python bench/run.py gate BAAI/bge-reranker-v2-m3 50   # a reranker over LongMemEval-S's nearest rounds, and its best score as a "not in memory" gate
bench/.venv/bin/python bench/run.py mab_lang 6k en,tr,zh rag,varvo_key,varvo_key_qlib   # MemoryAgentBench translated by the local model (VARVO_TRANSLATE_LLM)
bench/.venv/bin/python bench/run.py lme_m      # LongMemEval-M retrieval, all 500 questions: a 2.7 GB download and ~13 h of embedding on an M1, resumable
```

Corpora, the LoCoMo file, embeddings and stores are cached in `bench/data/` (not committed). The datasets carry their own licences, not Varvo's, and some forbid commercial use, so never commit them. Results go to `bench/results/<name>_<date>.json` with the machine they ran on.
