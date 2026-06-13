# The Data Generation Pipeline

> Code: `cbrec/triple_generation.py` and everything it orchestrates.
> Entry point: `src/gen.py`. Vocabulary: [glossary.md](glossary.md).

This is the most important — and least obvious — part of the project. Everything
the model learns from is produced here. If you understand this file, you
understand HealthBlogRec.

## The core idea: replay history, one interaction at a time

The pipeline does **not** query a database for "the current network." Instead it
**replays the entire interaction stream in timestamp order**, and maintains the
graph, activity counters, and eligibility sets *incrementally* as each event
arrives. When it reaches a real initiation, it snapshots the state *as it existed
at that instant* and emits training data.

Why bother? Because it guarantees **no temporal leakage**: a USP's features at
time *t* can only reflect what had happened before *t*. A model trained on these
features is being asked exactly the question it will face in production — "given
only the past, rank these candidates" — which is why the offline numbers are
trustworthy.

```mermaid
flowchart TD
    START["RecDataGenerator.generate_rec_data()"] --> LOAD["DataManager loads + trims<br/>ints_df (sorted by created_at)"]
    LOAD --> LOOP{"for each interaction<br/>in timestamp order"}
    LOOP --> JUP["apply any journal updates<br/>that occurred before this ts<br/>(timeAwareDict)"]
    JUP --> UPDST["update activity counters<br/>(recentActivityManager)"]
    UPDST --> ISINIT{"first time this user<br/>touched this site?<br/>(is_initiation)"}
    ISINIT -->|no| UPDACT["record interaction in<br/>activity counter"]
    ISINIT -->|yes| PERIOD{"which period?"}
    PERIOD -->|"before 2014<br/>(warm-up)"| GRAPH
    PERIOD -->|"2014–2020<br/>(generation)"| TRAIN["build RecContext →<br/>generate TRAIN triples"]
    PERIOD -->|"2021–2022<br/>(test)"| TEST["build RecContext →<br/>generate TEST context"]
    TRAIN --> WRITE["DatabaseWriter (async) →<br/>feature.sqlite + metadata.ndjson"]
    TEST --> WRITE
    GRAPH["update initiation graph<br/>(add edge source→existing authors)"] --> UPDACT
    WRITE --> GRAPH
    UPDACT --> LOOP
    LOOP -->|"hit generation_stop_timestamp"| DONE["final checkpoint"]
```

The loop lives in `generate_rec_data()` (line ~126) and `process_interaction()`
(line ~254). The three time boundaries are config values in `genconfig.py`:
`generation_start_timestamp` (2014), `test_generation_start_timestamp` (2021),
`generation_stop_timestamp` (2022).

## The stateful machinery

`RecDataGenerator.__init__` wires together a small set of collaborating state
objects. Each one answers a different question about "the world so far":

```mermaid
flowchart LR
    subgraph state["Online state maintained during replay"]
        EL["UserSitePairEligibilityManager<br/>eligibility.py"]
        NW["UserGraph + WccGraph<br/>network.py"]
        RA["RecentActivityManager<br/>recentActivityCounter.py"]
        TAD["TimeAwareDict (journals)<br/>timeAwareDict.py"]
    end
    EL -.->|"who is existing / eligible?"| Q1
    NW -.->|"indegree, outdegree,<br/>component, reciprocal, FoF?"| Q1
    RA -.->|"who is active? recent<br/>activity counts + recency?"| Q1
    TAD -.->|"which journals happened<br/>before now?"| Q1
    Q1["FeatureGenerator<br/>builds a USP's feature vector"]
```

| Object | File | Maintains | Feeds |
|--------|------|-----------|-------|
| `UserSitePairEligibilityManager` | `eligibility.py` | counts of journal updates per USP; the existing/eligible sets; site↔author maps | eligibility checks, candidate pool |
| `UserGraph` (+ `WccGraph`) | `network.py` | the directed initiation graph; weakly-connected components | network features (indegree/outdegree/component/reciprocal/FoF) |
| `RecentActivityManager` (a set of `RecentActivityCounter`s) | `recentActivityCounter.py` | sliding-window counts of journals/amps/comments/guestbooks; first-journal timestamps | activity features, the "active" set |
| `TimeAwareDict` | `timeAwareDict.py` | journal updates indexed by timestamp, consumed once | drives the eligibility/activity updates |

The activity counters use a neat trick: an `OrderedDict` keyed by timestamp lets
expiry be an O(1) pop from the left as the window slides forward
(`RecentActivityCounter.update_counts`). The `WccGraph` keeps component
membership up to date by merging components whenever an edge bridges two of them.

## From an initiation to a training triple

When an eligible initiation occurs during the generation period,
`RecContext.generate_train_features()` produces one or more **triples**:

```mermaid
flowchart TD
    INIT["initiation: source_user → target_site"] --> SRC["source USPs =<br/>all sites where source is eligible<br/>(usually 1)"]
    INIT --> TGT["target USPs =<br/>eligible authors on target_site"]
    INIT --> CAND["candidate pool =<br/>active ∩ eligible USPs<br/>(minus self, coauthors, existing ties)"]
    SRC --> PAIR
    TGT --> PAIR
    CAND -->|"random negative sample"| ALT["alt USP"]
    ALT --> PAIR["TRIPLE = (source, target, alt)"]
    PAIR --> POS["(source, target) → label 1"]
    PAIR --> NEG["(source, alt) → label 0"]
    POS --> FEAT["FeatureGenerator:<br/>12 USP features each<br/>+ 3 pairwise features"]
    NEG --> FEAT
    FEAT --> SAVE["DatabaseWriter.save_triples()<br/>→ feature.sqlite"]
```

Negative sampling here is **uniform random** from the eligible-active candidate
pool. Note what's stored is *features*, not raw IDs at scoring time: each triple
row references five `feature_id`s (source, target, alt, source-target pair,
source-alt pair), and identical feature vectors are deduplicated by content hash
(see below).

## Test contexts are different: rank the whole pool

In the test period there's no negative sampling. Instead
`generate_test_features()` materializes the **entire candidate set** as dense
matrices so the evaluator can score every candidate and find where the true
target ranked:

| Array | Shape | Meaning |
|-------|-------|---------|
| `source_usp_arr` | `(X, 2)` | source USPs (usually X=1) |
| `candidate_usp_arr` | `(Y, 2)` | every candidate USP, sorted by `site_id` |
| `target_inds` | `(Z,)` | indices into `candidate_usp_arr` that are the true target |
| `source_usp_mat` | `(X, 12)` | non-text features for sources |
| `candidate_usp_mat` | `(Y, 12)` | non-text features for candidates |
| `user_pair_mat` | `(X·Y, 3)` | pairwise features for every source×candidate combo |

The text embeddings are **not** stored here — they're joined in later at scoring
time by `reccontext_builder.build_reccontext_X` (see [modeling.md](modeling.md)).
This keeps `feature.sqlite` from ballooning with duplicated 768-d vectors.

A **predict** context is a test context with no target — used to generate the
recs that were actually emailed, and the ~1000 target-less "coverage" contexts
created at test-period start to measure reach.

## What a USP feature vector contains

`FeatureGenerator.generate_user_features` produces a **12-dimensional** non-text
vector per USP, and `generate_user_pair_features` produces **3** pairwise
features:

```
USP features (12):
  network (3):   indegree · outdegree · weakly-connected-component size
  activity (8):  for each of {journal, amp, comment, guestbook}:
                   count-in-window · hours-since-most-recent
  temporal (1):  hours since the author's first journal update

pair features (3):  are_weakly_connected · is_friend_of_friend · is_reciprocal
```

At model-training time these are concatenated with two 768-d RoBERTa journal
embeddings (source + candidate) to form the final input vector. The full layout
is documented in [modeling.md](modeling.md#the-feature-vector).

## Persistence: the async writer and feature dedup

Feature computation runs in the main process; disk I/O is offloaded to a
separate `WriterProcess` over a queue (`feature_extraction.py`). This lets the
CPU-bound replay keep moving while SQLite writes batch up (commits every
`feature_db_max_commit_size` = 500k inserts).

```mermaid
flowchart LR
    MAIN["main loop<br/>(compute features)"] -->|"queue items:<br/>feature / triple /<br/>test_context / metadata"| Q(["mp.Queue"])
    Q --> WP["WriterProcess"]
    WP -->|"batched commits"| SQL[("feature.sqlite")]
    WP -->|"append JSON line"| ND["metadata.ndjson"]
    MAIN -.->|"content-hash dedup (LruCache of feature_ids)"| MAIN
```

`feature.sqlite` holds three logical tables: `feature` (deduplicated numpy
arrays, serialized with a 1-byte dtype prefix), `triple` (training rows
referencing feature_ids), and `test_context` (test/predict rows referencing the
six matrices above). `metadata.ndjson` carries one rich metadata dict per
RecContext — eligibility flags, candidate counts, adjustment reasons — used for
slicing results during analysis.

## Checkpointing

Because a full run is ~50 hours, the entire `RecDataGenerator` is pickled at
milestones (`create_checkpoint`): before the generation period, before the test
period, and at the end. `gen.py --from-recent-checkpoint` resumes by replaying
to `current_interaction_ind` and continuing. The `__getstate__`/`__setstate__`
hooks drop and rebuild the (unpicklable) `DataManager`.

## Sharp edges and candid notes

These are real comments and behaviors in the code — worth knowing before you
trust or modify the pipeline.

- **The target-selection fallback is admittedly arbitrary.** At test time, if no
  author on the target site is currently *active*, the code forces one in for
  evaluation. With multiple eligible authors it picks the one who *joined the
  site most recently* — and the comment says so plainly: *"a very arbitrary
  selection criterion; random might literally be better"* (`reccontext.py:165`).
  The `test_target_usp_adjustment` field in metadata records when this happened
  so you can filter those cases.

- **Debug mode fabricates eligibility.** In `TestConfig`/debug runs,
  `DataManager` duplicates a journal row per user so everyone clears the
  3-update eligibility bar (`data.py:50`). Great for exercising code paths on
  tiny test data; obviously not a real-data behavior.

- **Amp timestamps are reconstructed.** "Amps" (reactions) weren't reliably
  timestamped in the source data, so `trim_data()` adds offsets drawn from a
  precomputed delay distribution (`reaction_ms_since_journal.npy`). The features
  built on amp recency are therefore approximate by construction.

- **`replace_config()` is explicitly hacky.** Its own docstring warns it "will
  NOT do everything you expect, and most config settings will be unaffected"
  (`triple_generation.py:115`). It exists to enable a few specific mutations for
  the predict path.

- **A cache is resized mid-run on a hunch.** At test-period start the feature
  array cache is shrunk from 5000 to 10 because test arrays are much larger,
  with the comment `FIXME is this reasonable?` (`triple_generation.py:202`).

- **The reuse cache mostly doesn't fire.** `FeatureGenerator`'s LRU cache keys on
  `(user, site, timestamp)`; since timestamps are essentially unique, repeat hits
  "basically don't happen" — the author says as much
  (`feature_extraction.py:64`). The exception is coverage generation, where the
  timestamp is held fixed and the cache is temporarily enlarged.

- **🕰️ Modern take.** The hand-rolled streaming state (eligibility sets, sliding
  windows, an incremental WCC union-find by hand) is exactly the kind of thing a
  modern **point-in-time feature store** (Feast, Tecton) or a stream processor
  (Flink/Kafka Streams) is built to do — with leakage-safety and backfills as
  first-class features rather than something you enforce by careful ordering and
  hope. The SQLite-blob feature table would be Parquet/Arrow today, and the
  ad-hoc content-hash dedup is what a feature store's entity keys give you for
  free. None of this means the original is wrong — it's a faithful, leakage-safe
  pipeline — just that you'd reach for off-the-shelf infrastructure now. More in
  [modernization.md](modernization.md).
