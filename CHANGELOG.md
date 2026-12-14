# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Added
- Key pattern `K:**` reads `K` itself and every key below it, for facts and the KG.
- KG `in_scope`, `get_relationships[_for_entities]` and `get_entities_for_fact[s]` accept a
  key pattern and read the matching subgraph (see docs/knowledge-graph.md).
- `Client.view(context_key, schema_name=None)` returns a `ClientView` sharing the client's
  database and clients; creating one does no DB I/O, and views are usable from any thread.
- SFT and DPO pass `chat_template_kwargs` (training option, or per record) to the chat template.
  Training warns when completions start with an empty think block (see docs/training.md).

### Changed
- An SFT record's `reasoning` key, ignored until now, is trained as the reply's reasoning trace;
  the run log counts the records that carry one.
- Writing with a key pattern (`*`, `?`) raises `ValidationError` instead of storing it as a key.
- Building from source requires setuptools 77.0.3 or later; the license is declared as the SPDX
  expression `Apache-2.0`.
- A client and its views share one embedding store per dimension and one `KGStore` per schema.
  `EmbeddingAdapter`, `EntityEmbeddingAdapter`, `atomic.Protocol` and `KGStore` take a
  `StoreCache` in place of factory, format and schema.

### Fixed
- KG scope resolution includes every `:` prefix of a key, not only `key:value` pairs.
- `ContextQuery.ask_without_facts` takes `temperature` and `max_tokens` instead of `**kwargs`;
  passing `rag` no longer injects retrieved facts, it raises `TypeError`.

## [0.5.1] - 2026-11-01

### Added
- `Database.dispose()` closes the pooled connections, e.g. before a process exits.

### Changed
- Requires appinfra 0.14 with its `sql` and `fastapi` extras: SQLAlchemy 2.1 and psycopg 3
  (instead of psycopg2) come from there, as do fastapi and uvicorn. Requires llm-infer 0.8.1.
- `Fact.outgoing_relationships` / `incoming_relationships` raise on access instead of
  returning an empty list; edges are read through the relationships client.

## [0.5.0] - 2026-10-25

### Added
- `llm_kelt.conversation.ConversationFactory`: bundles `lg`/`config`/`compactor`
  and satisfies saia's `ConversationFactory` Protocol (`create()`,
  `create_from_state()`). `Conversation` also inherits
  `SerializableConversationLike`.
- SFT manifests can store shared prompt text once in `data.templates` (keyed by
  `template_id(text)`, its SHA-256, in full or as the first 32 hex characters); records
  carry `{template, slots, output}` and are rendered to plain instructions before training.
- `completion_only_loss` training option (SFT and prompt tuning): excludes prompt
  tokens from the loss. Default off.
- `kelt train run --pending` trains the whole manifest queue without prompting; manifests
  move through `running/` to `completed/` or `failed/` (error recorded), exit 1 on any failure.
- `kelt.train.manifest.status(adapter)` returns the latest submission's state and result,
  reading manifest metadata only.
- SFT, DPO and prompt tuning support Qwen3.5/Qwen3.8 and compressed-tensors checkpoints
  (dequantized at load). Models load with their saved class; LoRA targets default per family.
- Training series: a manifest with `series` set adds its data as a set of that series; each
  build retrains from the base model on all of the series' sets. Lookups via
  `kelt.train.manifest.series()` / `find_set()` and `kelt train series`. See docs/training.md.
- Any training series can be deployed by commit (`kelt.train.manifest.deploy()`, `active()`);
  sets and builds take JSON annotations; `prune()` / `drop()` / `wipe()` delete a series'
  weights, a series, or an adapter key. Replace deploys never leave the key undeployed.

### Changed
- **Breaking:** every kelt table is renamed to `kelt_<name>` (`kelt_atomic_facts`,
  `kelt_embeddings_384_f16`, ...), with its indexes, constraints and sequences. Schema
  revision 007 applies the rename on the next `ensure_schema()`; all processes sharing a
  schema must upgrade together, and SQL naming kelt tables must use the new names.
- Revision 007 also changes `kelt_content.id` to bigint, the type of the columns referencing
  it (rewriting the table under an exclusive lock), and drops 17 indexes, plus one per
  embedding table, whose columns lead another index of the same table.
- `ensure_schema()` raises `ConflictError` on a schema with kelt tables but no version table,
  instead of using the tables. Create schemas with `ensure_schema()`, not `create_all()`.
- Revisions before 005 are removed: new schemas are created only by `ensure_schema()`, and a
  schema at an older revision must be recreated.
- The `training` extra requires current releases: `transformers>=5.18`,
  `trl>=1.14`, `peft>=0.21`, `torch>=2.13`, `accelerate>=1.15`, `datasets>=5.0`,
  `bitsandbytes>=0.50`. transformers 4.x is no longer supported.
- The trainers and all ML-stack code moved to `llm_kelt.training.runtime`
  (`lora`, `dpo`, `prompt`, `model`, `dataset`, `merge`, `peft_config`), so type-checking
  against the training API no longer analyses torch, transformers, peft, trl or datasets.
  **Breaking:** trainers require `base_model`; `Config.to_peft_config()` moved to
  `runtime.peft_config`.
- Minimum `appinfra` raised to 0.13.0 (`appinfra.cas`, used by training lineage).
- LoRA `target_modules` defaults to the model family's set (resolved after loading) instead of
  a fixed Qwen2.5 list. A pre-quantized checkpoint always loads with its stored config, also
  with `quantize=False`.
- `dev` extra allows pytest-asyncio 1.x (was `<1.0`).
- `sqlalchemy` is capped below 2.1, which breaks `sqlalchemy-utils`.
- Manifest submit is atomic: `pending/` never holds a partially written manifest, and a
  concurrent submit for the same key fails instead of overwriting.
- SFT and prompt-tuning data are tokenized from the chat template directly, which
  drops a stray end-of-turn token TRL appended after templates ending in a newline
  (e.g. Qwen). The LoRA trainer now also accepts `prompt`/`response` record fields.

### Fixed
- Saving a manifest whose inline records contain nested objects no longer fails
  after the manifest was loaded from YAML.
- LoRA and prompt-tuning training work on transformers 5 (which removed
  `warmup_ratio`); `warmup_ratio` is converted to warmup steps, rounded up as
  transformers does, so DPO runs may get one more warmup step than before.
- Training a model with bfloat16 weights no longer crashes in the fp16 grad scaler:
  a manifest that sets neither `fp16` nor `bf16` trains such models in bf16.
- Compressed-tensors checkpoints with a quantized KV cache load for training; the
  `kv_cache_scheme` is ignored at load, since training does not use it.
- Schema upgrades of an existing database run on the client's own database connection and
  its configured settings, instead of a separate connection that could fail to connect.
- `alembic downgrade` from the head revision runs the downgrade; it was skipped as
  "already at head".
- `ensure_schema()` creates `kelt_conv_sessions`, which it skipped unless
  `llm_kelt.conversation.storage.db` was imported first; revision 007 adds it where missing.
  `DbSessionStorage` is exported from `llm_kelt.conversation`.
- Revision 006 drops `fact_embeddings` only in the schema being upgraded, not in `public`.

## [0.4.5] - 2026-09-07

### Changed
- `etc/pg.yaml` `pgserver.name` is now `llm-works-pg` (was `kelt-pg`), matching
  the canonical shared name used by sibling llm-works packages so
  `make pg.server.up` is idempotent across a shared local container.
  **Existing local containers:** rename with `docker rename kelt-pg llm-works-pg`
  (or `podman rename kelt-pg llm-works-pg`), or delete and re-create.
- Minimum `appinfra` dependency bumped to 0.11.0 (faceted AppBuilder API).

### Docs
- Quickstart and examples updated to appinfra v1 APIs.

## [0.4.4] - 2026-09-03

### Security
- Docker quickstart commands bind to loopback (`127.0.0.1:25432:5432`)
  instead of all interfaces.

### Fixed
- `python -m llm_kelt.examples.quickstart` prints a prerequisite message
  with a copy-pasteable docker command and exits 1 when Postgres+pgvector
  is unreachable, instead of surfacing a raw `psycopg2.OperationalError`
  traceback.

### Changed
- Default port for the shipped `etc/pg.yaml` is `25432` (was `7632`) so
  the defaults don't silently collide with a local Postgres on `5432`;
  override via `DATABASE_URL` or `INFRA_PGSERVER_PORT`.

### Docs
- README adds a "Database prerequisite" section for the quickstart and
  example scripts; `docs/quickstart.md` Path B docker command aligned to
  the shipped default so the copy-paste flow works with no extra config.

## [0.4.3] - 2026-08-31

### Fixed
- `examples/` bundled in the wheel; `python -m llm_kelt.examples.quickstart`
  runs after `pip install llm-kelt`.
- `__version__` falls back to `0.0.0.dev0` on uninstalled source checkouts
  instead of raising `PackageNotFoundError`.
- `LoraConfig` re-exported from `llm_kelt.training` so `lora_training.py`
  imports run after `pip install`.
- `conversation.py` uses the `extra=` kwarg for `FileSessionStorage.save()`
  (was calling the removed `metadata=` name).
- `lora_training.py` resolves the llm-infer URL from the default backend
  and no longer double-appends `/v1` when hitting `/models`.
- `lora_training.py` overrides `bf16=True, fp16=False` in its training
  config so the trainer's precision matches how modern GPUs load the
  base model (avoids a torch AMP grad-scaler crash on bf16 tensors).

### Changed
- Example scripts renamed to descriptive names (`facts_and_context.py`,
  `rag_retrieval.py`, `training_export.py`, `lora_training.py`,
  `conversation.py`); reading order now in README.
- Default `etc/llm.yaml` ships only the `local` backend; `anthropic` and
  `openai` blocks retained as commented reference (uncomment + install the
  matching SDK to enable).

## [0.4.2] - 2026-08-29

### Added
- Python 3.14 support: CI matrix covers 3.11–3.14 and package metadata declares
  the tested range.

### Fixed
- `llm-kelt` CLI now runs after `pip install llm-kelt`: bundled etc/ ships
  inside the wheel so config resolution no longer fails on a fresh install.
- Auto-embed no longer logs spurious warnings when no embedder is configured.

## [0.4.1] - 2026-08-27

### Added
- `CONTRIBUTING.md` with DCO sign-off requirements for external contributions.

## [0.4.0] - 2026-07-28

### Added
- `SchemaMode` enum exported from `llm_kelt` (`ENSURE` / `VERIFY` / `SKIP`); `SKIP`
  lets read-only consumers construct a `Client` without pulling `pgvector`/`numpy`.
- `EmbeddingAdapter.get_embeddings(fact_ids, model)` for batch embedding retrieval
  in a single query (eliminates N+1 patterns).
- `EntityStore.delete_in_scope(scope_key, entity_type=None)` for bulk entity
  deletion in a single statement; matches `scope_key` exactly and cascades to
  related data via FKs.
- `context=` kwarg on atomic write methods (`assertions.add`, `solutions.record`,
  `predictions.record`, `directives.record`), embedding adapters,
  `embed_missing_facts`, and (as `embedder_context=`) `ContextQuery.ask`, for
  embedder cost/usage tracking.

### Changed
- **Breaking:** `Client`, `ClientFactory`, and `ScopedClient` take
  `schema_mode: SchemaMode` in place of `ensure_schema: bool`.
  `True` → `SchemaMode.ENSURE`; `False` → `SchemaMode.VERIFY`.

### Fixed
- Embedding tables are now bound to the configured Postgres schema explicitly,
  instead of relying on `search_path` fallback. Schemas other than the connection
  default now work end-to-end.
- `ModelCache.get_or_create` is now thread-safe; concurrent first-touch no longer
  raises `InvalidRequestError: Table ... is already defined`.
- `ensure_table()` is now race-safe and schema-aware; concurrent first-touch from
  multiple workers no longer collides, and tables in non-default schemas are
  detected correctly.
- `Float16Store` row decoding accepts both `pgvector.HalfVector` and `list[float]`,
  fixing a silent "no embeddings found" degradation when a same-session
  upsert-then-read hit the ORM identity map (raised
  `'list' object has no attribute 'to_list'`).
- Alembic bookkeeping moved from `alembic_version` to `alembic_version_kelt`,
  avoiding collision with neighbor libraries. **Existing installs:** stamp the
  new table manually before upgrading with the specific Kelt revision you were
  on — do not `SELECT` from `alembic_version`, which may hold a neighbor
  library's revision if the table was shared. Installs coming from v0.3.x are
  at revision `006`:

  ```sql
  INSERT INTO schema.alembic_version_kelt (version_num) VALUES ('006');
  ```

### Documentation
- Full rewrite under `docs/`: quickstart, concepts, atomic memory, context and
  RAG, conversation, training, knowledge graph, multi-schema, CLI reference,
  glossary. Every snippet grep-verified against the shipped API.
- Removed `docs/spec/` (pre-1.0 design material misaligned with the shipped API)
  and `docs/usage.md` (superseded by the split tutorials).
- README rewritten around a minimal working example; corrected
  `kelt.adapters.lora.base_path` YAML nesting.

## [0.3.0] - 2026-06-08

### Added
- `FactEntityStore.link(if_not_exists=True)` for idempotent fact-entity linking using PostgreSQL
  upsert; avoids session corruption from `IntegrityError` on duplicate keys
- Dynamic dimension routing for embedding adapters: embeddings automatically route to
  dimension-specific tables (e.g., `embeddings_256_f16`, `embeddings_384_f16`) based on
  vector length, enabling multi-model embedding support without schema changes
- `default_dimensions` parameter for `EmbeddingAdapter` and `EntityEmbeddingAdapter`:
  optional fallback for `get_embedding()` and `delete_embedding()` when dimensions not specified
- `embedding_dimensions` parameter for `KGStore` to configure default embedding dimensions
- Knowledge Graph layer (`llm_kelt.memory.kg`) for entity-centric knowledge management
  - Canonical entities with alias-based deduplication and scoped visibility
  - Entity relationships, fact-entity linkage, and reference tracking
  - Batch queries: `get_by_names()`, `get_relationships_for_entities()`, `get_entities_for_facts()`
- Fact relationships layer (`llm_kelt.memory.atomic.relationships`): `RelationshipsClient`
  + `RelType` enum (`contradicts`, `supports`, `supersedes`, `derived_from`, `related_to`)
  for typed graph edges between atomic facts. Recursive CTE traversal with PG14+ cycle
  detection; symmetric types normalize ID ordering; per-context edges via `context_key`.
- `AssertionsClient.get_many(fact_ids)` for batch fact retrieval by ID
  (eliminates N+1 query patterns)
- `Conversation.to_dict()` / `Conversation.from_dict()` for serializing conversation state
  (enables mid-loop pause/resume by persisting messages and token count)
- Hard context limit enforcement: `max_tokens` is now a guaranteed cap, not just a compaction trigger
- `ContextOverflowError` raised BEFORE adding a message that would exceed `max_tokens`
- `Config.tokenizer` option for accurate token counting (accepts `Callable[[str], int]`)
- `CompactionGuard` protocol for validating compaction quality with retry/escalation
- Pre-built compaction guards: `token_reduction()`, `preserve_keywords()`, `max_summary_tokens()`
- `CompactionGuardError` raised when guards fail after all retries exhausted
- `AsyncCompactor` base class for I/O-bound compaction strategies (e.g., LLM summarization)
- `Conversation.append_async()` for non-blocking compaction in async contexts
- Warns at construction when `AsyncCompactor` is used (reminds to use `append_async()`)
- Raises `RuntimeError` if sync `append()` triggers async compaction
- `Client.embeddings` public property for entity-type agnostic vector storage
  (enables custom embeddings for non-fact entities like queries or documents)
- `EmbeddingClient` re-exported from `llm_kelt` for type hints
- Embedding quantization framework (`llm_kelt.embedding`) with pluggable storage formats:
  - F32 (pgvector `vector`) — full precision, native similarity search
  - F16 (pgvector `halfvec`) — 2x compression, native similarity search
  - I8 (bytea + scalar quantization) — 4x compression, application-side search
  - I4 (bytea + packed 4-bit) — 8x compression, application-side search
  - `Factory` for creating embedding clients with automatic table creation
  - `Config.prefix` option for custom table names (tenant/application isolation)
- `DeleteResult` dataclass for atomic fact deletion results (`.deleted`, `.not_found`, `.count`)
- `EmbeddingAdapter.delete_orphans(dry_run=False)` to clean up embeddings for deleted facts
- `kelt atomic vacuum [--dry-run]` CLI command for orphan embedding cleanup
- `llm_kelt.ensure_schema(lg, pg, schema_name=None)` top-level helper for
  embedding kelt into a foreign database. Provides a public migration path for
  consumers who have a `PG` instance but don't want to construct a full `Client`
  just to run migrations, without reaching into `core.*` modules. Shares its
  migration-setup sequence with `Client(ensure_schema=True)` via
  `Database.ensure_schema()` so both entry points run the same steps.
- Re-export `SchemaStatus` and `SchemaState` from `llm_kelt` so callers can
  inspect the result of `ensure_schema()` without importing from `core.*`.
- Conversation layer with stateful dialogue management (`llm_kelt.conversation`)
  - `Conversation` class with token tracking and automatic compaction
  - `Message`, `ToolCall`, and `Role` types (FieldDict-based, zero serialization overhead)
  - Sliding window and LLM-summarizing compaction strategies
  - File-based and PostgreSQL session storage backends
  - `kelt session` CLI commands for listing, showing, and deleting sessions
  - Example script (`examples/05_conversation.py`)
- Debug logging for conversation compaction (messages/tokens before/after, timing, usage ratio)
- `TieredCompactor` and `AsyncTieredCompactor` for two-phase compaction: trims large tool
  outputs first (web_fetch, web_search, etc.), only summarizes if still over threshold.
  Preserves conversation structure better than eager summarization.
  - Supports guards with retry/escalation (parity with `SummarizingCompactor`)
  - `trim_threshold_tokens` param for token-based trimming (uses tokenizer instead of chars)

### Changed
- **Breaking**: Embedding config format changed to use `llm_infer.client.Factory.embeddings_from_config()`.
Config keys: `model_name` → `model`, added `type` (provider: "openai"/"google"), `rate_limit`,
`retry`.
- **Breaking**: Removed `Embedder` class from `llm_kelt.inference`. Use
  `llm_infer.client.EmbeddingClient` instead (provides retry with exponential backoff).
- **Breaking**: Renamed embedding storage client export: `EmbeddingClient` → `EmbeddingStoreClient`
  (avoids collision with `llm_infer.client.EmbeddingClient` for HTTP embedding generation).
- **Breaking**: `metadata` column renamed to `extra` across all tables (avoids SQLAlchemy conflict)
- **Breaking**: `metadata` parameter renamed to `extra` in storage APIs (`save()`, `record()`, `link()`, etc.)
- **Breaking**: `SummarizingCompactor` is now an `AsyncCompactor` (use `append_async()`, accepts guards)
- **Breaking**: Table `sessions` renamed to `conv_sessions` (avoids conflicts with agent tables)
- **Breaking**: Migration 006 replaces `fact_embeddings` table with format-specific tables
  (`embeddings_{prefix}_{dim}_{format}`, e.g., `embeddings_384_f16`). Existing embeddings
  must be regenerated after migration.
- **Breaking**: `Conversation.__init__` now requires `lg: Logger` as the first parameter
- **Breaking**: `FactClient.delete()` now returns `DeleteResult` instead of `bool`, accepts
  `int | Iterable[int]`, and automatically cleans up associated embeddings
- **Breaking**: `EmbeddingStore` replaced by `EmbeddingClient` with new quantization-aware API
  (import from `llm_kelt` or `llm_kelt.embedding`)
- `Conversation` moved from `llm_kelt.inference.query` to `llm_kelt.conversation.session`
  (re-exported from `llm_kelt.inference` for backward compatibility)
- `ContextQuery` now uses the new `Conversation` class with `messages_as_dicts()` for
  clean LLM API payloads
- `EmbeddingAdapter` now uses factory-based dynamic dimension routing: embeddings of different
  dimensions automatically route to the correct storage table (e.g., `embeddings_256_f16` vs
  `embeddings_384_f16`)
- `embed_missing_facts()` now requires `dimensions` parameter to specify output dimensions
- `pgserver.image` upgraded to `docker.io/pgvector/pgvector:pg18`; fully qualified
  registry lets Podman resolve it without `unqualified-search-registries` config

### Fixed
- `Conversation.split_for_compaction()` no longer cuts between an `assistant.tool_calls`
  and its tool result messages (avoids provider 400s on unmatched `tool_call_id`s)
- `TieredCompactor` rejects truncated summary responses (`finish_reason="length"`)
  and falls back to a sliding-window drop instead of applying the partial text
- `TieredCompactor` rejects summaries that fail to shrink the conversation
  (`after_tokens >= before_tokens`), falling back to a sliding-window drop
- `.env.yaml` include in `etc/llm-kelt.yaml` and `etc/models.yaml` is now
  optional (`!include?`) so configs load on fresh checkouts
- PG-dependent tests are deselected at collection time when Postgres is
  unreachable (matches appinfra's probe-and-drop pattern; replaces psycopg2 connection errors)
- Optional-dep tests using `pytest.importorskip("trl" | "peft")` are now
  ignored at conftest level via `collect_ignore` when those packages are absent
- Reduced flakiness in `tests/e2e/test_facts.py` by switching LLM calls to
  `temperature=0.0` and broadening the Python keyword assertion to accept any
  Python-ecosystem term (matches the existing pattern in the sibling category test).

### Documentation
- Add CLI reference (`docs/cli.md`) with full command documentation
- Expand README with prompt tuning, manifest-based training, and adapter registry examples
- Document training profiles table and stability detection features
- Add multi-schema operations example (`with_schema()`)
- Add conversation layer usage guide and CLI reference

## [0.2.0] - 2026-03-14

### Added
- DPO stacked adapters: VRAM-efficient reference model via adapter copying instead of loading a second model
- `kelt train merge` CLI tool for baking LoRA adapters into base model weights (required for VLM models where vLLM doesn't apply LoRA correctly)
- `extract_md5()` and `md5_matches()` utilities in storage module for flexible adapter version lookup (supports prefix..suffix notation)
- `Client.with_schema()` for per-operation schema selection without client caches
- `ScopedClient` for lazy-initializing schema-scoped operations
- `Database.scoped()` returning `ScopedDatabase` for session-level schema isolation
- `Source.schema_name` field for tracking training data provenance by schema
- `ManifestClient.get_manifest(md5)` for looking up manifests by adapter hash
- `kelt train deploy` CLI tool for deploying adapter versions
- `kelt train run --list-models` option to list available models
- `EmbeddingFilter` for flexible similarity search filtering with SQLAlchemy clause support
- Training stability detection: detects NaN gradients, loss spikes, and divergence
- Stability warnings in completed manifests (`unstable`, `stability_warnings` fields)
- Training parameter reproducibility: all effective params now persisted via `TRAINING_CONFIG_KEYS`
- Model-size-aware LoRA profiles with automatic detection (small/medium/large/xlarge)
- Gradient clipping support (`max_grad_norm`) in training config
- `--lora-profile` CLI option for manual profile override
- Symlink from adapter directory to completed manifest for traceability
- `ProfileDetectionError` exception for explicit handling of detection failures
- Prompt tuning as alternative PEFT method for large models (32B+) where LoRA can be unstable
- `use_rslora` parameter in LoRA config for rank-stabilized scaling (alpha/sqrt(r))
- `neftune_noise_alpha` in training config for embedding noise regularization

### Changed
- `create_server()` now requires `lg: Logger` as first parameter
- Adapter version IDs now use full MD5 hash instead of truncated
- Minimum TRL version bumped to 0.12 (required for conversational DPO format)
- **Breaking:** `ConfigurationError` renamed to `ConfigError`
- **Breaking:** `llm_kelt.core.exceptions` renamed to `llm_kelt.core.errors`
- **Breaking:** Removed `utc_now()` helper; use `datetime.now(UTC)` directly
- **Breaking:** Removed `reference_free` parameter from `train_dpo()` (TRL handles reference automatically)

### Fixed
- Add `readme` field to pyproject.toml so PyPI displays the README
- Update `create_server` docstring and architecture docs with new signature
- Add `max_grad_norm` to `_TRAINING_KEYS` for flat config override support
- SFT training now uses tokenizer's chat template for proper EOS token learning (errors if missing)
- DPO training data now uses chat message format for proper template handling
- BNB merge now preserves visual weights in index (fixes VLM model loading after merge)
- BNB merge falls back to standard path for non-sharded models instead of failing

## [0.1.0] - 2026-02-25

### Added

#### Core Data Collection
- Facts storage and retrieval with categories, sources, and confidence scores
- Feedback collection (positive/negative/dismiss signals with strength)
- Preference pairs for DPO training data (chosen/rejected responses)
- Interaction tracking (view, click, read, scroll events)
- Content storage with deduplication
- Directives management (standing, one-time, rules)
- Predictions tracking with resolution and calibration
- Context-scoped data isolation

#### Inference
- `ContextBuilder` for system prompt augmentation with facts
- `ContextQuery` for high-level context-aware LLM interactions
- Multi-backend LLM client (Anthropic, OpenAI, OpenAI-compatible APIs)
- `Embedder` for generating embeddings via OpenAI-compatible API
- RAG support with semantic fact retrieval using `RAGArgs`
- `embed_missing_facts` utility for batch embedding
- Similarity search with category filtering (SQL-level)

#### Training
- Export to DPO format (`dpo.export_preferences`) for TRL DPOTrainer
- Export to SFT format (`export_feedback_sft`) for supervised fine-tuning
- Export to classifier format (`export_feedback_classifier`) for binary classification
- LoRA training with QLoRA support (`train_lora`)
- DPO training (`train_dpo`)
- `lora.Config` and `RunConfig` for training configuration
- `AdapterRegistry` for managing trained adapters

#### Infrastructure
- PostgreSQL storage with pgvector extension for embeddings
- Alembic migrations for schema management
- GitHub Actions CI/CD pipeline
- Comprehensive test suite (unit, integration, e2e)

#### Documentation
- Example scripts for common workflows
- API reference documentation in README

[Unreleased]: https://github.com/llm-works/llm-kelt/compare/v0.5.1...HEAD
[0.5.1]: https://github.com/llm-works/llm-kelt/compare/v0.5.0...v0.5.1
[0.5.0]: https://github.com/llm-works/llm-kelt/compare/v0.4.5...v0.5.0
[0.4.5]: https://github.com/llm-works/llm-kelt/compare/v0.4.4...v0.4.5
[0.4.4]: https://github.com/llm-works/llm-kelt/compare/v0.4.3...v0.4.4
[0.4.3]: https://github.com/llm-works/llm-kelt/compare/v0.4.2...v0.4.3
[0.4.2]: https://github.com/llm-works/llm-kelt/compare/v0.4.1...v0.4.2
[0.4.1]: https://github.com/llm-works/llm-kelt/compare/v0.4.0...v0.4.1
[0.4.0]: https://github.com/llm-works/llm-kelt/compare/v0.3.0...v0.4.0
[0.3.0]: https://github.com/llm-works/llm-kelt/compare/v0.2.0...v0.3.0
[0.2.0]: https://github.com/llm-works/llm-kelt/compare/v0.1.0...v0.2.0
[0.1.0]: https://github.com/llm-works/llm-kelt/releases/tag/v0.1.0
