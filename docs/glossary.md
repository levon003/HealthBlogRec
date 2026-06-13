# Glossary

The code uses a compact, project-specific vocabulary that the variable names
assume you already know. This is the decoder ring. Read it once and the rest of
the codebase becomes legible.

## Entities

| Term | Code | Meaning |
|------|------|---------|
| **User** | `user_id` | A CaringBridge account. |
| **Site** | `site_id` | A CaringBridge blog/site. One site can have multiple authors. |
| **USP** (user/site pair) | `(user_id, site_id)`, often an `np.int64` 2-tuple | The atomic unit the model reasons about. *Not* a user and *not* a site, but a specific person **in their role as an author of a specific site.** The same person authoring two sites is two USPs. Almost every array in the codebase is indexed by USP. |
| **Journal update** | `journal_oid`, `journal_id` | A blog post. The text of the 3 most recent updates is what gets embedded with RoBERTa. |
| **Interaction** | row of `ints_df` | Any activity event: a journal update, an *amp* (a "like"), a *comment*, or a *guestbook* entry. The whole pipeline is a replay of the interaction stream in timestamp order. |

## The recommendation framing

| Term | Code | Meaning |
|------|------|---------|
| **Initiation** | `is_initiation` | The **first** time a given `user_id` interacts with a given `site_id`. This is the event the system tries to predict/encourage: one author reaching out to another's site for the first time. Initiations define both the training signal and the edges of the interaction graph. |
| **Source** | `source_user_id`, `source_usp_arr` | The author *making* a recommendation request / initiation — the person we'd email recommendations to. |
| **Target** | `target_site_id`, `target_usps`, `target_inds` | The site (and its eligible authors) the source *actually* initiated with. This is the ground-truth positive: the thing a good ranking puts near the top. |
| **Candidate** | `candidate_usp_arr`, `candidate_usp_mat` | The pool of USPs that *could* be recommended at this moment — every active & eligible author. At test time we score the whole pool and check where the target landed. |
| **Alt** (alternative) | `alt_usp`, `alt_feature_id` | A candidate sampled as a **negative** during training: a USP the source did *not* initiate with. (See [data-pipeline.md](data-pipeline.md) for the sampling.) |
| **Triple** | `triple` table, `RecContext.triples` | The training unit: `(source, target, alt)`. Stored as two labeled pairs — `(source, target) → 1` and `(source, alt) → 0`. The word "triple" is everywhere; it just means "one positive + one sampled negative, sharing a source." |

## User state (the three words that trip everyone up)

These describe a USP's status *at a given instant in the replay*. They are a
strict-ish hierarchy and are tracked in `eligibility.py` and
`recentActivityCounter.py`.

```mermaid
flowchart LR
    A["Author writes<br/>journal updates"] --> E["EXISTING<br/>(≥1 update on a site)"]
    E --> EL["ELIGIBLE<br/>(≥3 updates on a site)<br/>→ can be a rec TARGET"]
    A2["Any recent interaction<br/>(journal/amp/comment/guestbook)<br/>in the last 7 days"] --> AC["ACTIVE<br/>→ worth scoring right now"]
    EL -.->|"eligible AND active = a real candidate"| CAND["CANDIDATE pool"]
    AC -.-> CAND
```

| Term | Threshold | Why it exists |
|------|-----------|---------------|
| **Existing** | Has authored **≥1** journal update on the site. | Needed for the interaction graph: only existing authors can be the recipient of an initiation edge. |
| **Eligible** | Has authored **≥3** journal updates on the site (`config.journal_update_memory`). | The model needs 3 journal embeddings to build a USP's text features, and recommending a barely-started blog is undesirable. Only eligible USPs can be recommendation **targets**. |
| **Active** | Had *any* interaction within the activity window (default **1 week**, `config.activity_count_duration_ms`). | We only want to surface authors who are currently writing — a recommendation to a dormant blog is a bad experience. Candidates must be active. |

So the **candidate pool = eligible ∩ active** authors at the recommendation
timestamp.

## Process / evaluation terms

| Term | Code | Meaning |
|------|------|---------|
| **Generation period** | `generation_start_timestamp` (2014) → `test_generation_start_timestamp` (2021) | The window whose initiations become **training triples**. |
| **Test period** | `test_generation_start_timestamp` (2021) → `generation_stop_timestamp` (2022) | The window whose initiations become **test contexts** (full candidate sets to rank, no negative sampling). This is a strict **temporal** train/test split — the model is always evaluated on the future. |
| **RecContext** | `reccontext.RecContext` | One recommendation event, in any of three modes: *train* (emit triples), *test* (emit a full candidate matrix with known target), or *predict* (a full candidate matrix with **no** target — used to actually generate recs to email). |
| **Coverage** | `coverage.py`, `n_coverage_users` | A diagnostic: across all the recs generated, *which sites ever get surfaced, and how often?* Answers "can the system even reach most eligible authors, or does it pile recs onto a popular few?" At test-period start the pipeline picks ~1000 eligible-active users and generates target-less recs for them purely to measure this. |
| **Feature crosses (FC)** | comments in `feature_extraction.py` | Pairwise features computed *between* source and candidate (e.g. "are they reciprocal?", "friend-of-friend?"), as opposed to features of a single USP. |
| **Pointwise** | `get_pointwise_training_triples` | The model is trained pointwise (each `(source, candidate)` pair gets an independent 0/1 label + BCE loss) rather than with a pairwise ranking loss — even though the triple structure is right there. See [modernization.md](modernization.md). |

## Acronyms in the wild

- **SSE** — "Site Suggestion Email," the weekly recommendation email (`cbsend/`).
- **BPR** — Bayesian Personalized Ranking; referenced aspirationally in
  `evaluation.py` comments but the deployed model is a plain MLP, not BPR.
- **RAC** — `RecentActivityCounter`, the sliding-window activity counter.
- **WCC** — Weakly Connected Component (of the initiation graph), used for the
  `component_size` network feature.
- **MSI** — Minnesota Supercomputing Institute, the Slurm cluster everything ran on.
- **OID** — MongoDB ObjectID; the original data lived in MongoDB.
