# Phase 4 — Multi-Turn Query Rewriting & Citation-Grounded Generation

## Phase Goal & Prerequisites

Turn retrieved chunks and conversation history into accurate, fast, citation-verified answers using **Claude Haiku 5.5** for follow-up query rewriting and **Claude Sonnet 5.5** with Anthropic's native **Citations API** (`document` blocks), enforcing our **notes-first with explicit fallback** policy.

- **Prerequisite**: Phase 1 (`Settings`, `RetrievedChunk`, `CitationItem`, `ChatTurn`, `AnswerResponse`) and Phase 3 (`HybridRetriever`).
- **Outcome**: `src/rag/generation/prompts.py`, `rewriter.py`, and `answerer.py` resolve multi-turn follow-ups cleanly, attach character-verified PDF quotes (`cited_text`), and warn students clearly whenever a topic isn't in the uploaded lecture notes.

---

## Step 4.1: Prompt Design (`src/rag/generation/prompts.py`)

### What
Define two internal sentinel constants (`FALLBACK_SENTINEL = "[[FALLBACK]]"`, `PARTIAL_SENTINEL = "[[PARTIAL]]"`) and three focused system prompts: `REWRITE_SYSTEM_PROMPT`, `GROUNDED_SYSTEM_PROMPT`, and `FALLBACK_SYSTEM_PROMPT`.

### Why
- **Exam-Safe Grounding Boundaries**: Students revising for exams need to distinguish examinable lecture-note content from supplemental AI explanations. Using lightweight leading sentinel tokens lets Python classify `grounding` reliably without conflicting with Anthropic's Citations API (which cannot be paired with strict JSON structured output mode).
- **Direct Q&A Tone**: Instructing Claude to be concise, structured, and verifiable aligns directly with the **Direct Q&A knowledge assistant** experience.

### How to Implement
1. **`REWRITE_SYSTEM_PROMPT`**: Instruct Claude Haiku to rewrite the latest student question into a single short standalone search query using prior turns *only* to resolve pronouns/implicit references, preserving exact AI terms (`A*`, `BFS`, `DFS`, `alpha-beta`, `MDP`, `Q-learning`), and never answering the question.
2. **`GROUNDED_SYSTEM_PROMPT`**: Instruct Claude Sonnet to act as a university AI module teaching assistant:
   - Prioritize the attached lecture-note `document` blocks so Anthropic's Citations API attaches exact quotes.
   - If the documents do **not** answer the question at all, start the very first line with `[[FALLBACK]]` followed by an explicit notice (*"This topic isn't directly covered in the uploaded lecture notes. Here is a general AI explanation:"*) and a concise answer.
   - If the documents cover only **part** of the question, start with `[[PARTIAL]]` and clearly distinguish lecture-note facts from supplemental AI context.
3. **`FALLBACK_SYSTEM_PROMPT`**: Used when retrieval returns no chunks above `MIN_RELEVANCE_SCORE` (or when no PDFs are indexed yet); instructs Claude to open with *"This topic wasn't found in your uploaded lecture notes. Here is a general AI explanation:"* followed by a concise undergraduate-level explanation.

---

## Step 4.2: Multi-Turn Follow-Up Query Rewriter (`src/rag/generation/rewriter.py`)

### What
Implement `QueryRewriter.rewrite(question, history)` returning `(search_query, rewritten_query_or_none)`—skipping the LLM call on Turn 1 and calling `claude-haiku-5-5` on Turn 2+.

### Why
- **Zero-Cost First Turn**: Standalone initial questions don't need rewriting; returning `(question, None)` when `history` is empty saves ~300–500 ms latency and avoids an extra API call.
- **High-Recall Follow-Ups**: On Turn 2, questions like *"Give me an example of that"* or *"What is its space complexity?"* retrieve poor chunks on their own. Calling `claude-haiku-5-5` (`max_tokens=120`, `temperature=0.0`) resolves pronouns cleanly against the last 6 conversation turns.

### How to Implement
1. Check `if not history`: return `(question, None)` immediately.
2. Format `history` concisely (`ROLE: <content truncated to 400 chars>`) followed by `LATEST QUESTION: {question}`.
3. Call `client.messages.create` with `model=settings.claude_rewrite_model`, `max_tokens=120`, `temperature=0.0`, and `system=REWRITE_SYSTEM_PROMPT`.
4. Concatenate text blocks from `response.content`, strip whitespace, and fall back to `(question, None)` if empty; otherwise return `(rewritten, rewritten)`.

---

## Step 4.3: Citation-Grounded Answerer (`src/rag/generation/answerer.py`)

### What
Build `CitationAnswerer.generate(question, history, candidates)` to enforce the relevance threshold gate, construct Anthropic Citations-API `document` blocks, parse `block.citations` into deduplicated `[1]`, `[2]` markers and `CitationItem` objects, and determine the final `grounding` state.

### Why
- **Character-Verified Quotes & Token Savings**: Anthropic's native Citations API returns exact `cited_text` substrings mapped to `document_index`, eliminating hallucinated quotes/page numbers and excluding cited quote text from output token billing.
- **API Uniformity Compliance**: Anthropic requires all `document` blocks in a request to consistently enable or disable `citations`. Grounded calls pass all top-`K` chunks with `citations: {"enabled": True}`, while below-threshold fallback calls pass zero `document` blocks.

### How to Implement
1. **Relevance gate**: Compute `max_dense = max((item.dense_score for item in candidates), default=0.0)`. If `candidates` is empty or `max_dense < settings.min_relevance_score`, call `_generate_fallback(question, history)` using `FALLBACK_SYSTEM_PROMPT` and return `(answer, "general_fallback", [], 0)`.
2. **Build grounded Anthropic payload**:
   - Append prior `history` turns as `{"role": turn.role, "content": turn.content}` messages.
   - Convert each retrieved chunk into a `document` block (`type: "document"`, plain-text `source`, `title = f"{filename} ({page_label})"` where `format_page_label` formats `p. X` or `pp. X-Y`, `context = f"Course notes: {doc_title} | Section: {heading}"`, and `citations: {"enabled": True}`).
   - Append the final `user` message containing all `document` blocks plus `{"type": "text", "text": question}` and call `client.messages.create` with `model=settings.claude_model`, `max_tokens=1500`, `system=GROUNDED_SYSTEM_PROMPT`.
3. **Assemble & deduplicate citations (`_assemble_citations`)**:
   - Walk `response.content` blocks where `block.type == "text"`.
   - Append `block.text`, then inspect `block.citations`. For each citation whose `document_index` is in range, key by `(doc_idx, cited_text)` to avoid duplicate cards for repeated quotes.
   - Assign sequential `1`-based indices to new keys, build `CitationItem` (`filename`, `doc_title`, `page_start`, `page_end`, `heading`, `cited_text` falling back to `chunk.content[:240]`, and full `excerpt = chunk.content`), and append deduplicated `[N]` markers inline after the block text.
4. **Strip sentinels & classify `grounding`**:
   - Strip leading `[[FALLBACK]]` or `[[PARTIAL]]` tags cleanly.
   - Classify `grounding`:
     - `[[FALLBACK]]` with no citations → `"general_fallback"`
     - `[[PARTIAL]]` (or `[[FALLBACK]]` with citations) → `"partial"`
     - Citations present and no fallback sentinel → `"notes"`
     - Zero citations attached → `"general_fallback"` (safe default so ungrounded answers are never badged as `"notes"`).

---

## Phase 4 Verification Checklist

Create `tests/test_generation.py` with mocked `anthropic.Anthropic` responses and run `uv run pytest tests/test_generation.py -v`:

1. **Turn-1 Rewrite Bypass**: Empty history skips `claude-haiku-5-5` (`rewritten_query is None`).
2. **Turn-2 Rewrite Invocation**: Non-empty history invokes `QueryRewriter` and returns the rewritten standalone search query.
3. **Citations API Mapping & Deduplication**: Multiple text blocks citing the same `(document_index, cited_text)` reuse `[1]` and populate accurate `filename`, `page_start`, `page_end`, and `cited_text`.
4. **Fallback & Sentinel Handling**: Below-threshold `dense_score` triggers `"general_fallback"` with zero document blocks; `[[FALLBACK]]` and `[[PARTIAL]]` sentinels are stripped cleanly and reflected in `grounding`.
