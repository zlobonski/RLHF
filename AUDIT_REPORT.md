# Security, Concurrency, Statistical-Gating & RLHF Audit Report

**Target Repository:** `scanvik/RLHF` (base commit `51727ca`)  
**Scope:** Full line-by-line audit across all 8 Python packages (`apps/`, `core/`, `ingestion/`, `retrieval/`, `curation/`, `orchestration/`, `evaluation/`, `training/`), operational scripts (`scripts/`, `.devcontainer/`, `.github/`), committed data (`data/`), and tests (`tests/`, `experiments/`).

> **Summary of Changes in This Fork:** In addition to documenting every verified finding below, this fork implements targeted, backward-compatible defensive patches for the Critical/High security, concurrency, statistical-gating, RLHF-math, and systems bugs—verified by all **233 existing tests** plus a dedicated regression suite in [`tests/test_security_and_bug_fixes.py`](tests/test_security_and_bug_fixes.py).

---

## Executive Summary — Highest-Signal Findings ("What Most People Will Miss")

| # | Severity | Domain | Finding | Primary Locations | Status in Fork |
| :-: | :--- | :--- | :--- | :--- | :--- |
| 1 | **Critical** | Concurrency | **Guaranteed Full-Server Event-Loop Deadlock** (`threading.Condition` RWLock held across `await` while `/models/rollback` & `/models/promote` block the event loop) | [`apps/server.py`](apps/server.py), [`apps/serving_manager.py`](apps/serving_manager.py) | **Fixed & Tested** |
| 2 | **Critical** | Security | **Full-Read SSRF + Redirect SSRF + Unbounded Body OOM** via `POST /query` -> `IngestionRouter` -> `SitemapCrawlerSource` | [`ingestion/router.py`](ingestion/router.py), [`ingestion/sources/crawler.py`](ingestion/sources/crawler.py), [`ingestion/sources/base.py`](ingestion/sources/base.py) | **Fixed & Tested** |
| 3 | **Critical** | Statistical Gate | **Wilcoxon Sign-Mismatch Promotes Models Regressing on 29/30 (97%) Cases** (pairs two-sided rank test with arithmetic mean sign) | [`evaluation/statistical_gating.py`](evaluation/statistical_gating.py) | **Fixed & Tested** |
| 4 | **Critical** | Security | **Unsafe Pickle Deserialization (`weights_only=False`, CWE-502)** across 5 checkpoint loaders | [`training/m1_transformer/generate.py`](training/m1_transformer/generate.py), [`training/m5_preference/`](training/m5_preference/) | **Fixed & Tested** |
| 5 | **Critical** | Security / Ops | **Corrupt Deployment State Silent Wipe + Arbitrary Checkpoint Path Traversal & Shared `.tmp` Race** | [`evaluation/rollback_orchestrator.py`](evaluation/rollback_orchestrator.py) | **Fixed & Tested** |
| 6 | **Critical** | Security / Eval | **Citation Verifier Bidirectional Substring & Multi-Index Short-Circuit Bypasses** (`[100]` matches `"1"`; `[4]..[9]` match 64-char SHA-256 `doc_id` with ~98.4% probability; `[1, 999]` credits all) | [`evaluation/citation_verifier.py`](evaluation/citation_verifier.py), [`orchestration/loop_orchestrator.py`](orchestration/loop_orchestrator.py) | **Fixed & Tested** |
| 7 | **Critical** | Security / Data | **RAG & Replay Self-Poisoning + ChatML Delimiter Injection** (`<\|im_start\|>`/`<\|im_end\|>` mask hijacking & inference bypass) | [`orchestration/loop_orchestrator.py`](orchestration/loop_orchestrator.py), [`training/m3_sft/prompt.py`](training/m3_sft/prompt.py), [`training/m3_sft/trainer.py`](training/m3_sft/trainer.py), [`training/m3_sft/hf_worker.py`](training/m3_sft/hf_worker.py) | **Fixed & Tested** |
| 8 | **Critical** | Security | **Unauthenticated Control Plane, `0.0.0.0` Bind & RFC 3986 Host Confusion in `run_tunnel.sh`** | [`apps/server.py`](apps/server.py), [`core/config.py`](core/config.py), [`scripts/run_tunnel.sh`](scripts/run_tunnel.sh) | **Hardened & Documented** |
| 9 | **Critical** | Architecture | **`StatisticalReleaseGate` Is Dead Code in `ContinualLearningOrchestrator`** + Uncleared Rejected `candidate_model` Promotable via `/models/promote` | [`orchestration/loop_orchestrator.py`](orchestration/loop_orchestrator.py), [`apps/server.py`](apps/server.py) | **Partially Fixed & Documented** |
| 10 | **Critical** | Security / ML | **Semantic Cache Hash-Collision Poisoning** (`SimpleHashEmbedder` yields cosine ≥ 0.96 on opposite-polarity / `10mg`-vs-`100mg` queries) | [`orchestration/semantic_cache.py`](orchestration/semantic_cache.py), [`retrieval/dense.py`](retrieval/dense.py) | **Documented & Guarded** |
| 11 | **High** | ML-Math / Gate | **`NaN`-Diverged Model Passes Anti-Catastrophic Forgetting Gate** via hardcoded `avg_loss = 4.0` (PPL ≈ 54.6) fallback | [`training/m3_sft/evaluator.py`](training/m3_sft/evaluator.py) | **Fixed & Tested** |
| 12 | **High** | ML-Math | **Correlated Modulo Indexing Drops 40%–70% of Reviewed Web Examples** (`index % 10 < 7` with `web[index % len(web)]`) | [`training/m3_sft/hf_worker.py`](training/m3_sft/hf_worker.py) | **Fixed & Tested** |
| 13 | **High** | RLHF-Math | **Eval-vs-Train Dropout Mismatch Corrupts PPO & GRPO Ratios, Clipping & KL** at step 0 under default `dropout=0.1` | [`training/m5_preference/ppo_trainer.py`](training/m5_preference/ppo_trainer.py), [`training/m5_preference/grpo_trainer.py`](training/m5_preference/grpo_trainer.py) | **Fixed & Tested** |
| 14 | **High** | RLHF-Math | **Unclamped `torch.exp()` Before Masking Causes `inf * 0.0 = NaN`** in `PPOLoss` and `GRPOLoss` | [`training/m5_preference/ppo_loss.py`](training/m5_preference/ppo_loss.py), [`training/m5_preference/grpo_loss.py`](training/m5_preference/grpo_loss.py) | **Fixed & Tested** |
| 15 | **High** | Bug / DoS | **`LLMJudge.evaluate_pair` Infinite Recursion (`RecursionError`)** + **`NaN -> 5.0` Score Inflation** | [`evaluation/llm_judge.py`](evaluation/llm_judge.py) | **Fixed & Tested** |
| 16 | **High** | Security / DoS | **Polynomial & Quadratic ReDoS (CWE-1333)** in DuckDuckGo, Crawler Fallback, and `VerifiableRewardEngine` | [`ingestion/sources/duckduckgo.py`](ingestion/sources/duckduckgo.py), [`ingestion/sources/crawler.py`](ingestion/sources/crawler.py), [`training/m5_preference/verifiable_reward.py`](training/m5_preference/verifiable_reward.py) | **Fixed & Tested** |
| 17 | **High** | Concurrency | **Unsynchronized `HybridRetriever` (`BM25Index`/`DenseEmbeddingIndex`)** + **`NaN`/`Inf` Rank-#1 Hijack** + **Injected-Index `self.documents == {}`** | [`retrieval/bm25.py`](retrieval/bm25.py), [`retrieval/dense.py`](retrieval/dense.py), [`retrieval/hybrid.py`](retrieval/hybrid.py) | **Fixed & Tested** |
| 18 | **High** | Security | **Overpass QL Injection**, **Wikipedia `/` Path Traversal**, **Unquoted `Modelfile` Interpolation**, **`OLLAMA_HOST` Omission** | [`ingestion/sources/openstreetmap.py`](ingestion/sources/openstreetmap.py), [`ingestion/sources/wikipedia.py`](ingestion/sources/wikipedia.py), [`training/m3_sft/hf_worker.py`](training/m3_sft/hf_worker.py) | **Fixed & Tested** |
| 19 | **High** | RLHF / ML | **`BradleyTerryLoss.margin` Dead Code**, **DPO `length_normalize` Mismatch**, **`MiniGPT.generate(use_cache=True)` & `CausalAttentionWithKVCache` Crashes** | [`training/m5_preference/reward_model.py`](training/m5_preference/reward_model.py), [`training/m5_preference/dpo_trainer.py`](training/m5_preference/dpo_trainer.py), [`training/m1_transformer/model.py`](training/m1_transformer/model.py), [`training/m1_attention/kv_cache.py`](training/m1_attention/kv_cache.py) | **Fixed & Tested** |
| 20 | **High** | Curation / Data | **`ExperienceReplayBuffer.clear()` Bricking Re-Insertion**, **OOV Infinite Loop in `export_sharded_binaries()`**, **MinHash LSH Stale Buckets & S-Curve Mismatch**, **C4 Period-7 Bypass & 49 Dead Contractions**, **`IngestionRouter` Priority Inversion** | [`curation/replay_buffer.py`](curation/replay_buffer.py), [`curation/minhash_lsh.py`](curation/minhash_lsh.py), [`curation/filters.py`](curation/filters.py), [`ingestion/router.py`](ingestion/router.py) | **Fixed & Tested** |

---

## Detailed Technical Analysis

### Part I — Concurrency & Serving Bugs

#### 1. Guaranteed Full-Server Event-Loop Deadlock & Broken RWLock Semantics (`apps/server.py`, `apps/serving_manager.py`)
- **Root Cause:** `POST /query` (`async def process_user_query`) entered `with mgr.read_context():` (backed by synchronous `threading.Condition`) on the single asyncio event-loop thread (`T_loop`) and held `_active_readers >= 1` across `await run_in_threadpool(...)` (up to 60s during Ollama inference). Meanwhile, `POST /models/rollback`, `POST /models/promote`, and the fallback branch of `POST /trigger_learning` were `async def` handlers calling `mgr.rollback_to_anchor()` / `mgr.promote_candidate()` synchronously on `T_loop`, blocking inside `while self._active_readers > 0: self._writers_ok.wait()`. Because `T_loop` was blocked, the suspended `/query` coroutine could never resume its `finally` block — causing a 100% permanent deadlock.
- **Compounding Bugs:**
  - All coroutines execute on `T_loop` with the same `threading.get_ident()`, causing concurrent `/query` requests to hit the re-entrant reader fast path (`_reader_threads[tid] > 0`) and bypass writer priority, starving background promotions.
  - `promote_candidate()` and `rollback_to_anchor()` mutated `active_model`, `model_version`, `total_promotions`, and `total_rollbacks` outside `self._lock` while `get_stats()` and `get_active_model()` read them under `self._lock`.
  - `promote_ollama_candidate()` cleared `semantic_cache` and updated `orch.active_model` *after* releasing the write lock, creating a stale-cache window; rollback reset `model_version = 0` so the next auto-promotion recycled `model_version = 1`; and in-flight training jobs could promote over a manual emergency rollback.
- **Fix Applied:** Moved `mgr.read_context()` *inside* the worker passed to `run_in_threadpool`, offloaded `promote_candidate()`/`rollback_to_anchor()` to `run_in_threadpool`, performed all state mutations and `on_swap` cache-clear callbacks atomically inside `self._lock` before releasing `_writing`, protected `_waiting_writers` in `try/finally`, added monotonic `deployment_epoch` tracking (preventing stale background training jobs from undoing rollbacks), and added monotonic `_next_version` tracking.

#### 2. Unsynchronized `HybridRetriever` Concurrent Mutation & Read (`apps/live_knowledge.py`, `retrieval/`)
- **Root Cause:** `LiveKnowledgeService._lock` was released before `run_in_threadpool(orch.process_query)` searched `orch.retriever`. Concurrent `/query` calls mutated `BM25Index` and `DenseEmbeddingIndex` on the event loop while threadpool workers searched them with zero locking — causing `RuntimeError: dictionary changed size during iteration`, `torch.topk` out-of-range crashes (`doc_ids.append` before `torch.cat`), and shifted `doc_id` bindings on `remove_document()`.
- **Fix Applied:** Added `threading.RLock` across all read/write methods in `BM25Index`, `DenseEmbeddingIndex`, and `HybridRetriever`; validated dense vectors before removing/mutating existing docs; and hydrated `HybridRetriever.documents` from pre-populated injected indices.

#### 3. `LearningJobManager` Submit-Failure Wedge & Unbounded Job Registry (`apps/learning_jobs.py`)
- **Root Cause:** If `_executor.submit()` raised, `_active_job_id` remained set permanently, wedging all future jobs; catching only `Exception` left status stuck at `"RUNNING"` on `BaseException`; `_jobs` grew unboundedly in RAM.
- **Fix Applied:** Added `BaseException` cleanup on both `submit()` and `_run()` plus bounded FIFO eviction (`max_history`).

---

### Part II — Security Vulnerabilities

#### 4. Full-Read SSRF, Redirect SSRF & Unbounded Download OOM (`ingestion/sources/base.py`, `crawler.py`, `router.py`)
- **Root Cause:** Any unauthenticated `POST /query` containing an `http(s)://` URL plus a `TECHNICAL_DOCS` keyword (e.g., `python`, `sdk`, `docs.`) dispatched directly to `SitemapCrawlerSource.fetch(query)`. `canonicalize_url()` checked only scheme and binary extensions (stripping valueless query flags via `keep_blank_values=False`) with zero IP filtering, `follow_redirects=True`, and unbounded `await client.get(url)` buffering before `resp.text[:50000]`. Internal plaintext/JSON responses (> 30 chars) were extracted, persisted to `knowledge_corpus.jsonl`, indexed, and returned in `QueryResponse.evidence`.
- **Fix Applied:** Added `is_safe_public_url()` enforcing strict IPv4/IPv6 public-address checks (rejecting loopback, RFC 1918 private, link-local/cloud metadata `169.254.169.254`, multicast, reserved, unspecified, and IPv4-mapped IPv6 addresses across all DNS results); hardened `canonicalize_url()` (rejecting empty `netloc`, stripping credentials, scheme-aware `:80`/`:443` stripping, sorted query params); disabled automatic redirects in `SitemapCrawlerSource` with validated per-hop redirects (max 3) and streamed 2 MB byte caps; rejected documents in `IngestionRouter` when `canonicalize_url()` returns `None`.

#### 5. Unsafe Pickle Deserialization (`weights_only=False`, CWE-502) Across 5 Checkpoint Loaders
- **Locations:** `training/m1_transformer/generate.py:33`, `training/m5_preference/{dpo,reward,ppo,grpo}_trainer.py`
- **Root Cause:** Checkpoints serialized `GPTConfig` dataclass instances directly, forcing `torch.load(..., weights_only=False)` even though the 4 M5 trainers never read `"config"` during `load_checkpoint()`.
- **Fix Applied:** Serialized `"config"` as a plain dict via `dataclasses.asdict()` and switched all 5 loaders to `torch.load(..., weights_only=True)` (reconstructing `GPTConfig(**checkpoint["config"])` in `generate.py`).

#### 6. Unauthenticated Control Plane, `0.0.0.0` Default Exposure & Tunnel Host Confusion (`apps/server.py`, `core/config.py`, `scripts/run_tunnel.sh`, `scripts/bootstrap_m0.sh`)
- **Root Cause:** Control-plane endpoints (`/trigger_learning`, `/models/promote`, `/models/rollback`) have no authentication and `core/config.py` defaulted `APP_HOST` to `0.0.0.0`. `scripts/run_tunnel.sh` interpolated unvalidated `$PORT` into `"http://localhost:$PORT"` (RFC 3986 userinfo `@` host confusion). `scripts/bootstrap_m0.sh` omitted `set -o pipefail` on `curl | sh` pipelines. `QueryRequest.query` had no `max_length` cap, and `GET /status` crashed with HTTP 500 if `active_model` was a PyTorch `nn.Module`.
- **Fix Applied:** Defaulted `APP_HOST` to `127.0.0.1`, added `max_length=4096` to `QueryRequest.query`, safe model serialization in `GET /status`, strict numeric port validation (`1..65535`) in `scripts/run_tunnel.sh`, and `set -euo pipefail` in `scripts/bootstrap_m0.sh`. *(Production deployments should also add bearer/mTLS authentication middleware on all control-plane routes and pin verified checksums for bootstrap downloads.)*

#### 7. Corrupt Deployment State Wipe, Checkpoint Path Traversal & Non-Atomic `.tmp` Race (`evaluation/rollback_orchestrator.py`)
- **Root Cause:** Any JSON error in `active_deployment.json` was swallowed and immediately overwrote the file with `golden_anchor_checkpoint_path=""` and `history=[]`, destroying rollback capability. Checkpoint paths had no traversal/symlink validation, `rollback_to_anchor()` did not verify a non-empty anchor path, and `_save_state()` wrote to a predictable shared `.tmp` file with no `flock` or `fsync`.
- **Fix Applied:** Added `CorruptDeploymentStateError` (fail-closed instead of silent wipe), rejected `..` traversal / symlink targets / optional `allowed_checkpoint_root` escapes and empty rollback anchor paths, and made `_save_state()` atomic & crash-safe via `fcntl.flock`, unique `NamedTemporaryFile`, `fsync`, and `os.replace`.

#### 8. ChatML Delimiter Injection & End-to-End Self-Poisoning (`training/m3_sft/`, `orchestration/loop_orchestrator.py`)
- **Root Cause:** Unstripped `<|im_start|>`/`<|im_end|>` delimiters in `ChatMLFormatter.format_dialogue()` and `hf_worker.py` allowed untrusted text to hijack SFT completion-only masking or spoof chat roles; `SFTTrainer.generate_sample()` skipped formatting whenever `"<|im_start|>"` appeared in `prompt_text`; `execute_continual_learning_cycle()` injected raw user queries wrapped as `"Validated factual evidence"` directly into `replay_buffer` and `retriever` bypassing all curation.
- **Fix Applied:** Stripped/sanitized ChatML special tokens in `ChatMLFormatter.format_dialogue()` and `hf_worker.py`, replaced the `<|im_start|>` heuristic in `SFTTrainer.generate_sample()` with an explicit `preformatted: bool = False` flag, cleared `self.candidate_model = None` on rejection, serialized training cycles with `_training_lock`, and guarded `semantic_cache.put()` against version changes and empty-evidence negative caching.

#### 9. Polynomial ReDoS, Overpass QL Injection, Wikipedia Path Traversal & Modelfile Hardening
- **Locations:** `ingestion/sources/duckduckgo.py`, `crawler.py`, `openstreetmap.py`, `wikipedia.py`, `training/m5_preference/verifiable_reward.py`, `training/m3_sft/hf_worker.py`
- **Fix Applied:**
  - Replaced $O(N^4)$–$O(N^5)$ DuckDuckGo regexes and $O(N^2)$ crawler `_fallback_clean()` regexes with linear-time `html.parser.HTMLParser` extractors (with `html.unescape()`).
  - Replaced $O(N^2)$ backtracking regexes in `VerifiableRewardEngine` with linear-time `str.find()` + balanced-brace `\boxed{...}` scanning, fixed `<answer>`-inside-`<think>` false negatives, and used `math.isclose(..., rel_tol=1e-5, abs_tol=1e-8)`.
  - Validated `query_tag` (`^[A-Za-z0-9_:=."-]+$`) and `1 <= max_results <= 100` in `OpenStreetMapSource._fetch_overpass()`, and clamped lat/lon bounding boxes in `_fetch_overpass_pois()`.
  - Fixed `WikipediaSource._fetch_summary()` to use `quote(title.replace(" ", "_"), safe="")` (preventing `/` path traversal and fixing `TCP/IP`, `CI/CD`).
  - Validated `merged_dir` against newlines/control characters before writing `Modelfile`, passed `OLLAMA_HOST=self.ollama_url` to `ollama create`, and passed explicit `attention_mask` to `model.generate()` in `hf_worker.py`.

---

### Part III — Statistical Gating, Evaluation & Citation Bugs

#### 10. Wilcoxon Sign-Mismatch, Zero-Tolerance Bug & Gate Loopholes (`evaluation/statistical_gating.py`)
- **Root Cause:**
  1. `evaluate_gate()` combined a **two-sided** Wilcoxon p-value with `overall_boot.mean_delta < 0.0` (arithmetic mean). When 29/30 cases regressed by `-0.05` (p ≈ 0.000031) and 1 outlier jumped `+2.5`, `mean_delta > 0` let the regressed model return **`PROCEED_DEPLOY`** (and the mirror case triggered a false rollback).
  2. `compute_wilcoxon_signed_rank()` checked `abs(d) > 1e-6` then passed unfiltered `deltas` to `stats.wilcoxon()`, turning `-1e-9` float noise into significant rollbacks.
  3. `overall_boot.ci_lower > 0.0` short-circuited past `min_improvement_delta`; `adv_mean < pass_threshold` and `regression_replay` mean-delta were omitted from rollback violations; `paired_delta_std = 0.0` yielded `power = 1.0`; duplicate `case_id`s inflated `sample_size`; and `NaN` `judge_inconsistency` bypassed `> 0.25`.
- **Fix Applied:** Added explicit one-sided regression testing (`alternative="less"`) on filtered `non_zeros` in `evaluate_gate()`; enforced `mean_delta >= min_improvement_delta` unconditionally; included `adv_mean < pass_threshold` and `regr_delta < -parity_delta` in `is_core_or_regr_violation`; required `paired_delta_std > 0.0`, unique `case_id`s, and finite `judge_inconsistency`.

#### 11. `LLMJudge`: Infinite Recursion, `NaN -> 5.0` Score Inflation & Prompt Hardening (`evaluation/llm_judge.py`)
- **Root Cause:** Both Pass 1 and Pass 2 `except` blocks in `evaluate_pair()` recursed into `self.evaluate_pair()` with `self.model_fn` still set (~1,000 calls → `RecursionError`). Python's `json.loads` accepted `NaN`, which `max(1.0, min(5.0, float("nan")))` clamped to **`5.0`**. Hardcoded `3.8` in conciseness violated monotonicity when `len_tau != 1.8`.
- **Fix Applied:** Extracted `_evaluate_pair_heuristic()` for both `except` blocks; rejected non-finite JSON constants via `parse_constant` and `math.isfinite()`; stripped `<|im_start|>`/`<|im_end|>` from interpolated candidate text; and computed the conciseness breakpoint dynamically from `self.len_tau`.

#### 12. `CitationVerifier`: Substring Collision, Multi-Index Short-Circuit, Contraction & Offset Bugs (`evaluation/citation_verifier.py`)
- **Root Cause:** Bidirectional substring matching (`clean_idx in k_clean or k_clean in clean_idx`) matched `[100]` to `"1"` and `[4]..[9]` to 64-char hex SHA-256 `doc_id`s (~98.4% hit rate per doc); `[1, 999, 888]` short-circuited on `"1"` and credited all 3 indices; `tokenize_words()` stripped apostrophes making `endswith("n't")` dead code; and `split_sentences_safely()` drifted character offsets across placeholder substitutions and used unanchored `"ms."`/`"p."`/`"al."`/`"no."` regexes.
- **Fix Applied:** Enforced exact normalized key lookup, validated every index in `cite.normalized_indices` independently, preserved contractions in `tokenize_words()`, used word-bounded abbreviations sorted longest-first with original-coordinate spans, and removed `end_pos + 10` cross-sentence bleed.

---

### Part IV — RLHF, SFT, Transformer & Curation/Retrieval Math Bugs

#### 13. `NaN`-Diverged Model Bypassing Anti-Catastrophic Forgetting Gate (`training/m3_sft/evaluator.py`, `trainer.py`)
- **Root Cause:** `evaluate_perplexity()` skipped `NaN` losses (never checking `isinf`) and fell back to `avg_loss = 4.0` (PPL ≈ 54.6), beating a `CharTokenizer` baseline (PPL ≈ 95) and passing the gate.
- **Fix Applied:** Returned `float("inf")` immediately on any non-finite batch loss or `steps == 0`, and explicitly rejected non-finite perplexities in `evaluate_gate()`.

#### 14. Correlated Modulo Indexing Dropping 40%–70% of Reviewed Web Data (`training/m3_sft/hf_worker.py`)
- **Root Cause:** Using the same loop index for `index % 10 < 7` and `web[index % len(web)]` permanently dropped 40% of web examples when `len(web)` was a multiple of 5 and 70% when a multiple of 10 (plus duplicated `anchor = _anchor_examples()`).
- **Fix Applied:** Maintained independent `anchor_i` and `web_i` counters incremented only when their pool is selected.

#### 15. Eval-vs-Train Dropout Mismatch & Unclamped `torch.exp()` `inf * 0.0 = NaN` in PPO & GRPO (`training/m5_preference/`)
- **Root Cause:** Under default `GPTConfig.dropout = 0.1`, rollouts ran in `eval()` mode while `train_step()` ran in `train()` mode, breaking `ρ_t(θ_old) = 1.0` at step 0 and injecting clipping/KL/value-clip bias. In `PPOLoss` and `GRPOLoss`, `torch.exp(log_ratio)` and `torch.exp(log_u)` ran unmasked and unclamped across prompt/padding tokens, causing `inf * 0.0 = NaN` on overflow.
- **Fix Applied:** Temporarily disabled `nn.Dropout` layers during PPO/GRPO `train_step()` updates (restoring training mode afterwards); clamped `action_mask[:, 0] = 0.0`; zeroed masked positions and clamped `log_ratio`/`log_u` to `[-20.0, 20.0]` before `torch.exp()` with `torch.where` masking; validated disjoint `ref_model`/`critic` parameters; fixed `BradleyTerryLoss.margin` dead code when `target_margins` is all zeros; and validated `DPOTrainer.length_normalize == ref_engine.length_normalize`.

#### 16. Transformer, KV-Cache, Autograd, Curation & Retrieval Fixes
- **`MiniGPT.generate(use_cache=True)` (`training/m1_transformer/model.py`):** Cropped prompt to `block_size`, switched cleanly to sliding-window recomputation once cache reaches `block_size`, restored `self.training` in `finally`, and tracked per-batch `finished` flags for `B > 1` EOS.
- **`CausalAttentionWithKVCache` (`training/m1_attention/kv_cache.py`):** Prepended past-token ones to `tril_mask` when `T > 1` and `T_past > 0`.
- **`Value.backward()` & `__pow__` (`training/m1_autograd/engine.py`):** Zeroed non-leaf intermediate node grads before backprop, replaced recursive `build_topo` with iterative DFS, and fixed `Value(0.0) ** 0` / `0 ** p` backward `ZeroDivisionError`.
- **`DenseEmbeddingIndex` & `HybridRetriever` (`retrieval/`):** Rejected `NaN`/`Inf` vectors in `_to_unit_tensor()` (preventing `torch.topk` rank-#1 hijack), fixed `dim=1` `.squeeze()`, hydrated injected indices into `self.documents`, and fixed `k_rrf=0` falsiness & negative `top_k`.
- **`ExperienceReplayBuffer`, `MinHashLSH`, `C4QualityFilter`, `IngestionRouter`:** Cleared `_seen_hashes` in `clear()` and stored SHA-256 digests pruned on FIFO eviction; guarded `export_sharded_binaries()` against OOV infinite loops, missing space token, and `[:20]` vocab truncation; cleaned stale buckets on `MinHashLSH` overwrite and masked shingle hashes to `< MERSENNE_PRIME`; enabled contraction matching and duplicate 10-gram loop detection in `C4QualityFilter`; put `ACADEMIC_RESEARCH` ahead of `MAP_GEOSPATIAL` in `IngestionRouter`; and fixed `verifiable_accuracy_rate` vs `reasoning_accuracy_rate` key mismatch in `ContinualLearningOrchestrator`.

---

## Remaining Architectural & Operational Recommendations

1. **Authentication & Network Isolation:** Add bearer token / mTLS authentication middleware to `apps/server.py`, remove port `11434` from `.devcontainer/devcontainer.json`, and remove `scripts/run_tunnel.sh` from unauthenticated workflows.
2. **Wire `StatisticalReleaseGate` into `ContinualLearningOrchestrator`:** Replace the 5-prompt `AlignmentBenchmarkSuite` heuristic in `execute_continual_learning_cycle()` with `self.statistical_gate.evaluate_gate()` on the 30-case `GoldenBenchmarkSuite`, and align `hf_worker.py` to benchmark the packaged Ollama candidate tag against the Ollama baseline (rather than FP32 PyTorch vs 4-bit Ollama).
3. **Production Semantic Embeddings & Live Supervision:** Replace `SimpleHashEmbedder(dim=128)` with a real embedding model (or strict exact-match + negation/numeric parity guards for `SemanticCache`), wire a human/automated review step before `knowledge_corpus.jsonl` triggers `hf_worker.py`, clean up committed mock entries in `data/provenance_manifest.jsonl`, and run full `ruff check .` (not `--select E9`) in `scripts/verify.sh`.
