# Modeling: Features, Models, Training & Evaluation

> Code: `cbrec/modeling/` and `cbrec/modeling/models/`.
> Hyperparameter sweeps: `cbrec/experiment/`.
> Upstream data: [data-pipeline.md](data-pipeline.md).

The modeling task is a **pointwise binary classification** framing of ranking:
score each `(source, candidate)` pair with a number in `[0, 1]`, then rank
candidates by that score and check where the true target landed.

## The feature vector

Every model consumes the same fixed-length row, assembled at scoring time by
`reccontext_builder.build_reccontext_X`. With the defaults in `genconfig.py`
(`user_feature_count=12`, `user_pair_feature_count=3`, `text_feature_count=768`)
the row is **1563** columns:

```
n_cols = 2·(user_feature_count + text_feature_count) + user_pair_feature_count
       = 2·(12 + 768) + 3 = 1563
```

```mermaid
flowchart LR
    subgraph row["one input row (1563 dims)"]
        S["[0:12]<br/>source<br/>non-text"]
        C["[12:24]<br/>candidate<br/>non-text"]
        P["[24:27]<br/>pair<br/>features"]
        ST["[27:795]<br/>source<br/>RoBERTa (768)"]
        CT["[795:1563]<br/>candidate<br/>RoBERTa (768)"]
    end
```

> ⚠️ **Don't be fooled by the number 27.** It's the offset where the non-text
> block ends (`12 + 12 + 3`), *not* the count of source features. Source non-text
> is 12 columns. The `FeatureManager` (`preprocess.py`) lets you address slices
> symbolically — `get_feature_indices('source', 'text')`, `('*', '~text')`, etc.
> — which is what makes feature-ablation experiments one config line instead of a
> code change.

The non-text 12 = 3 network + 8 activity + 1 temporal; the 3 pair features are
`are_weakly_connected · is_friend_of_friend · is_reciprocal`. See
[data-pipeline.md](data-pipeline.md#what-a-usp-feature-vector-contains).

The two 768-d RoBERTa vectors are mean-pooled over the author's 3 most recent
journal updates by default (`pool_text_feature=0`; alternatives are max-pool and
concatenate). They're looked up and joined in by `text_loader.TextLoader`, which
caches embeddings in an LRU and can pre-load all ~1M journal embeddings into RAM.

## The model zoo

All models are tiny `nn.Module`s selected by `model_config.model_name` in
`ModelTrainer.create_net()`. They output **raw logits** (no final sigmoid) —
the sigmoid lives in `BCEWithLogitsLoss` and in scoring.

```mermaid
flowchart TD
    IN["input row (1563)"] --> SEL{model_name}
    SEL --> LN["LinearNet"]
    SEL --> SN["SimNet"]
    SEL --> CN["ConcatNet"]
    SEL --> LSN["LearnedSimNet"]
    SEL --> IN2["InteractionNet"]
```

| Model | File | Learns? | Idea | Status |
|-------|------|:---:|------|--------|
| **LinearNet** | `linearnet.py` | ✔ | Concatenate the whole row, push through a 2-hidden-layer MLP (ReLU + dropout, no-bias output). The workhorse — this is the **deployed field-study model**. | Primary |
| **SimNet** | `simnet.py` | ✘ | No parameters: take cosine (or L2) similarity between the source slice and the candidate slice. A pure-similarity baseline; "train" with 0 epochs. | Baseline |
| **LearnedSimNet** | `learnedsimnet.py` | ✔ | A bi-encoder (DSSM/Sentence-BERT-style): project source and candidate independently, then take similarity of the two embeddings. Optional shared encoder. | Experimental |
| **ConcatNet** | `concatnet.py` | ✔ | Encode source and candidate separately, concatenate the two encodings, then an MLP head. | Partial / experimental |
| **InteractionNet** | `interactionnet.py` | ✔ | Form the outer product of source × candidate features (explicit pairwise interactions), flatten, MLP. Expressive but `n_input²`-wide. | Experimental |

`cf.py` is a stub (a citation, no implementation). The shared-feature branches in
`LearnedSimNet`/`InteractionNet` are present but untested per their comments.

**LinearNet at a glance** (`linearnet.py`):

```mermaid
flowchart LR
    X["x (1563)"] --> F1["fc1 → n_hidden"] --> R1["ReLU + dropout"]
    R1 --> F2["fc2 → n_hidden"] --> R2["ReLU + dropout"]
    R2 --> F3["fc3 → 1 (no bias)"] --> OUT["logit"]
```

## The training loop

`ModelManager` (`manager.py`) is the façade: it owns a `FeatureManager`
(preprocessing) and a `ModelTrainer` (`train.py`), and handles save/load via a
JSON manifest that points at the `.pt` weights, the pickled scaler, and the
metrics arrays.

```mermaid
sequenceDiagram
    autonumber
    participant MG as model_gen.py
    participant MM as ModelManager
    participant FM as FeatureManager
    participant MT as ModelTrainer
    MG->>MM: ModelConfig + cached X_train_raw, y
    MM->>MM: 99% / 1% train-validation split
    MM->>FM: fit_transform(X_train)  (drop/encode cols, fit StandardScaler)
    MM->>FM: transform(X_valid)
    MM->>MT: train_model(X_train, y, X_valid, y_valid)
    loop each epoch
        MT->>MT: shuffle, minibatch, forward
        MT->>MT: BCEWithLogitsLoss, backward, optimizer.step()
        opt every 1/validation_rate epochs
            MT->>MT: validation loss/acc, checkpoint if best
        end
        opt train loss below 0.001
            MT->>MT: early stop
        end
    end
    MM->>MM: save scaler + best .pt + metrics + manifest.json
```

Notable specifics:

- **Loss / optimizer:** `BCEWithLogitsLoss`, Adam (betas/eps configurable),
  optional `OneCycleLR` schedule (`train_scheduler_name`).
- **Labels come in pairs** from the triples: `(source, target)=1`,
  `(source, alt)=0`.
- **Best-checkpoint selection** is by *validation loss*, saved as
  `basename_e{epoch}.pt`; the chosen epoch is recorded as
  `best_model_description` in the manifest.
- **Early stopping** is a hard threshold on *training* loss (`< 0.001`) — crude,
  and unrelated to generalization.

## The baselines

By the project's "a baseline is anything that needs no training" definition
(`evaluation.py`), the non-neural comparators are scored directly from the
replay state:

- **Non-personalized:** `MostRecentJournal`, `MostJournals`,
  `MostRecentInitiation`, `MostInitiations` — rank candidates purely by their own
  recency/volume.
- **Personalized:** `ClosestToStart` (temporal proximity of first journal),
  `CosineSimilarity` (raw cosine of feature vectors — i.e. what `SimNet`
  computes).

These were computed via a separate path (`notebook/eval/BaselineCompute.ipynb`)
and are the "can a dumb heuristic do this?" reference for the learned models.

## Offline evaluation at scale

Evaluation ranks the full candidate set per test context and records ranking
metrics into NDJSON. The metrics (`evaluation.py`): `rank_of_target`,
`reciprocal_rank`, and `ndcg_{1,5,10,50}`, plus per-context bookkeeping
(`n_usps_scored`, `n_sites_scored`, raw target score). USP scores are reduced to
**site** scores (an author site can have several eligible authors) before
ranking. `coverage.py` aggregates, across all contexts, how often each site
surfaces in the top-N (Welford streaming stats) — the system's *reach*.

The performance problem: a hyperparameter sweep trains hundreds of models, and
naively each evaluation would re-assemble every feature matrix and re-look-up
every embedding. The fix is a **two-phase split**:

```mermaid
flowchart TD
    subgraph once["build once"]
        TC["test_contexts in feature.sqlite"] --> GR["generateRecMd.py"]
        TL["TextLoader.cache_all_journals()"] --> GR
        GR --> PKL["reccontextN.pkl<br/>(X_test fully assembled)"]
    end
    subgraph many["per model in the sweep"]
        PKL --> EV["evaluateModelFromCacheMp.py<br/>(multiprocessing pool)"]
        MODEL["trained model"] --> EV
        EV --> NDJSON["*_test_metadata.ndjson<br/>per-context metrics"]
        EV --> COV["coverage pickles"]
    end
    NDJSON --> NB["Jupyter: compare, pick model"]
```

Three evaluator variants exist with increasing speed: `evaluateModels.py`
(streams contexts from the DB), `evaluateModelFromCache.py` (reads the pre-built
pickles sequentially), and `evaluateModelFromCacheMp.py` (the multiprocessing
version that overlaps pickle-loading with scoring). `submitEvalFromDirectory.py`
fans a whole model directory out to Slurm; `--test-only` runs final test
evaluation on a single chosen model.

A subtlety worth knowing: `build_reccontext_X` **drops candidates with
insufficient journal text** (fewer than 3 embeddings), and re-indexes
`target_inds` to compensate. If the *target itself* lacks text it raises — that
context is unscorable.

## Hyperparameter sweeps

`experiment/config_gen.py` is a config-and-script generator, not a runner. An
`Experiment` writes one `config_{i}.json` per cell of a grid plus the matching
`sbatch`/shell scripts into `configs/ outputs/ scripts/ sbatch/`. The committed
examples are the actual paper sweeps — e.g. the field-study grid over
`train_max_lr × LinearNet_n_hidden × train_weight_decay × LinearNet_dropout_p`
with 3 replicates (540 configs), feature-ablation grids, and an Adam
random-search. Each config is trained by `experiment/model_gen.py`, which loads
the cached `X_train_raw.pkl`/`y_train_raw.pkl`, trains, and saves.

```mermaid
flowchart LR
    EXP["Experiment grid<br/>(config_gen.py)"] --> CFGS["N × config.json<br/>+ sbatch scripts"]
    CFGS --> SLURM["Slurm array"]
    SLURM --> MGN["model_gen.py ×N"]
    MGN --> MODELS["N trained models"]
    MODELS --> EVALDIR["submitEvalFromDirectory.py"]
```

## Candid notes for the modeler

- **Pointwise BCE on data that screams "pairwise."** The triples are literally
  `(positive, negative)` per source, yet training optimizes independent 0/1
  cross-entropy with a 0.5 threshold rather than a ranking loss (BPR/pairwise
  hinge/softmax-CE over the candidate set). The `evaluation.py` comments even
  muse about BPR. A pairwise or listwise objective is the most natural upgrade
  and would align the training objective with the NDCG/MRR you actually report.

- **"Learning the dot product is notoriously hard."** A code comment
  (`evaluation.py:72`) wonders whether cosine similarity should just be a *shared
  feature* fed to the model rather than something the net must rediscover. That
  instinct is correct and underlies `LearnedSimNet`.

- **Two-tower is half-built.** `LearnedSimNet`/`ConcatNet` are the bi-encoder
  architectures that modern retrieval would actually deploy (precompute candidate
  embeddings, ANN search), but they're experimental here while the dense
  cross-feature `LinearNet` is what shipped. With ~1563 features and a small MLP
  that was the pragmatic choice for a one-off study.

- **Validation is 1% by split, early-stop is a magic number.** Fine for a sweep
  where you pick the best config post-hoc; not what you'd standardize on.

- **🕰️ Modern take.** RoBERTa-base mean-pooling (2019-era) would today be a
  stronger sentence-embedding model (e.g. a current `sentence-transformers`
  bi-encoder or an instruction-tuned embedding model), the bespoke train/eval
  loop would be Lightning/Hugging Face `Trainer`, the sbatch-script generator
  would be an experiment tracker + sweep agent (W&B/Optuna), and serving would
  precompute candidate tower embeddings into an ANN index (FAISS/ScaNN) instead
  of scoring every pair with a cross-encoder MLP. See
  [modernization.md](modernization.md).
