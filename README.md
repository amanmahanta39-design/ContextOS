# ContextOS

**Adaptive Context Engineering for AI Agents** (Problem Statement PS11)

AI agents often receive too much context: long documents, old results and instructions. ContextOS selects, ranks, compresses and checks the information an agent receives, while keeping rules and dependencies.

**Research question:** can an agent match a full-context baseline while using substantially fewer tokens?

**Status:** hackathon MVP in a single file, `contextos.py`.

## How it works

```
request -> Understanding -> Retrieval -> Reranking -> Compression -> Assembly and Validation -> agent
                                ^
                          Context Store

```

| Module | What it does | 
| ----- | ----- | 
| 1\. Context Store | Validates records (documents, conversation, memory, instructions, task history) with Pydantic and stores them in a local Qdrant database. SQLite keeps version history for update and rollback. | 
| 2\. Understanding | Groq extracts intent and entities, with a rule-based fallback. Very vague requests get a clarification question. | 
| 3\. Dynamic Retrieval | Semantic search for up to 20 records. Protected records and dependencies are always added. Past chat is not searched. If current context is supplied, a sufficiency check runs first. | 
| 4\. Reranking | Deterministic scoring with no LLM (details below). | 
| 5\. Compression and Deduplication | Removes exact and contained near duplicates. Runs **deterministic extractive compression first** (zero LLM calls, preserving numbers, identifiers, dates, and negations). Falls back to Groq compression only if the extractive result still does not fit and at least half the chunk can fit. Rejects LLM output that adds numbers or fails a validation call. | 
| 6\. Assembly and Validation | Builds the final context and restores any required item that is missing. | 

Protected records are never compressed or dropped, so the context can exceed the budget. This is reported as a warning.

## Coverage of PS11 capabilities

| Capability | Status | 
| ----- | ----- | 
| Understand objective and stage | Intent detected; stage detected by keyword rules | 
| Retrieve from multiple sources | Done | 
| Rank by relevance | Done | 
| Remove redundancy | Done (exact and contained duplicates) | 
| Compress without losing facts | Done (extractive-first preserving numbers/identifiers/negations + validated LLM fallback) | 
| Keep instructions and constraints | Done (pinned) | 
| Update context as tasks progress | Partial: rebuilt for each request | 
| Adapt budgets to models and tasks | Partial: rule-based by task, not by model | 

## Reranking

| Stage | Retrieval | BM25 | Entity | Recency | Source | 
| ----- | ----- | ----- | ----- | ----- | ----- | 
| plan | 0.20 | 0.20 | 0.20 | 0.05 | 0.35 | 
| locate | 0.35 | 0.30 | 0.20 | 0.05 | 0.10 | 
| execute | 0.20 | 0.25 | 0.15 | 0.25 | 0.15 | 
| verify | 0.25 | 0.25 | 0.25 | 0.05 | 0.20 | 

* A dependency scores at least 70% of the record that needs it.

* Constraints and their dependencies are pinned.

* Other records are marked `high` (at least 60% of the best unpinned score) or `optional`.

* The `locate` weights are used when understanding confidence is below 0.5.

The weights are starting values and have not been tuned.

## Setup

Requires Python 3.10 or newer.

```
git clone https://github.com/amanmahanta39-design/ContextOS.git
cd ContextOS
python -m pip install -r requirements.txt

```

Create a `.env` file in the same folder:

```
GROQ_API_KEY=your_key_here
GROQ_MODEL=openai/gpt-oss-20b

```

The first run downloads the `all-MiniLM-L6-v2` embedding model.

## Usage

```
python contextos.py init
python contextos.py add --type instructions --content "Always answer in three bullet points."
python contextos.py ingest --file notes.pdf
python contextos.py ask --query "When is the project deadline?"
python contextos.py chat

```

`ask` returns the selected context as JSON. `chat` also answers. Other commands: `search`, `history`, `update`, `rollback`, `delete`. Options for `ask` include `--stage`, `--budget` (chosen from the task if omitted, up to 3500) and `--top-k`.

## Full-context comparison

```
python contextos.py compare material.txt questions.txt rules.txt

```

This answers each question with all the material and again with ContextOS (1500-token budget), and records Groq token usage in `results.csv`. "Correct" means the expected keyword appears in the answer, so check answers by hand. The included material is synthetic.

### Results (Synthetic Test)

One run of 15 questions on 28 December 2026, using `openai/gpt-oss-20b`:

| Method | Correct | Total tokens | 
| ----- | ----- | ----- | 
| Full context | 15/15 | 77,747 | 
| ContextOS | 15/15 | 35,366 | 

ContextOS used **about 55% fewer tokens** with the same score. The token totals include its own Groq calls. This is a small **synthetic test**: the material is made up and regularly structured, each question asks for a single fact, and correctness is keyword matching.

### Second test: library documentation (`real.txt`)

10 questions on about 2,500 words of Python standard library docstrings (`real.txt`, `real_q.txt`), with `openai/gpt-oss-20b`:

| Version | Full context | ContextOS | Token savings | 
| ----- | ----- | ----- | ----- | 
| Previous (LLM compression only) | 9/10, 47,759 tokens | 8/10, 36,936 tokens | \~23% fewer tokens | 
| Updated (Extractive-first compression, 29 Dec 2026) | 9/10, 45,335 tokens | 8/10, 23,194 tokens | **\~49% fewer tokens** | 

Switching to deterministic extractive compression first eliminated failed LLM compression retry spikes and cut ContextOS's token usage on `real.txt` by an additional **\~13,742 tokens** (from 36,936 down to 23,194).

> **Manual verification note (`results.csv`):** Script keyword matching scored both methods `0` on the `textwrap.shorten` placeholder question because they returned a Unicode ellipsis (`…`) instead of ASCII dots (`[...]`). Full included brackets (`[…]`), while ContextOS returned `…` (and correctly reported `'...'` on the combined question). The only substantive miss was the unanswerable `shutil` license cost question, where ContextOS answered *"It is free."* from prior knowledge instead of *"I do not know."*

To reproduce:

```
python contextos.py compare real.txt real_q.txt rules.txt

```

Not yet measured: information retention, retrieval relevance (nDCG@5 / Recall@5), and performance on multi-step tasks.

## Offline evaluation

```
python contextos.py evaluate real.txt real_q.txt rules.txt

```

At four budgets, this reports whether the expected answer text is in the selected context, whether the rules were kept, and the context size. It uses no Groq requests.

### Results on `real.txt` (29 Dec 2026)

| Budget | Answer in context | All rules kept | Avg context tokens | Full context | 
| ----- | ----- | ----- | ----- | ----- | 
| 500 | 8/10 | 10/10 | 492 | \~4,968 | 
| 1000 | 10/10 | 10/10 | 995 | \~4,968 | 
| 1500 | 10/10 | 10/10 | 1,492 | \~4,968 | 
| 2500 | 10/10 | 10/10 | 2,483 | \~4,968 | 

## Tests

```
python -m pytest test_contextos.py -q

```

The tests use stand-ins for Groq and the embedding model. They check pipeline logic, not answer quality.

## Limitations

* Stage detection uses simple keyword rules.

* The token budget adapts to the task, not to the model.

* Groq calls add token cost and are subject to rate limits.

## AI tools declaration

* **Claude (Anthropic):** design planning, debugging and fixes in `contextos.py`, the comparison command, tests, synthetic test data and initial README.

* **ChatGPT (OpenAI):** design and module work shared within the team.

* **Gemini (Google):** deterministic extractive compression integration, evaluation updates, and README updates.