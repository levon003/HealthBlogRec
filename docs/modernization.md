# Modernization Notes: "What would you do today?"

This file collects, in one place, the candid "if you were starting this in
2026, you'd probably…" observations that are sprinkled through the other docs.

**Read this in the right spirit.** HealthBlogRec is a 2021 research artifact that
did its job: it supported a published feasibility study and was re-run for paper
revisions through 2024. The notes below are *not* a defect list. Many choices
that look dated were the right call under the actual constraints — a fixed
dataset, a single Slurm cluster, a paper deadline, and the ML tooling that
existed at the time. The goal here is to help a future reader (or a future
revival of this work) calibrate which parts are essential ideas versus
incidental plumbing.

## At a glance

| Area | What the code does | What you'd reach for today | Why it matters |
|------|--------------------|-----------------------------|----------------|
| Feature pipeline | Hand-rolled streaming replay maintaining eligibility/activity/graph state, leakage-safe by careful ordering | A **point-in-time feature store** (Feast, Tecton) or stream processor (Flink, Kafka Streams) | Leakage-safety, backfills, and online/offline parity become first-class instead of invariants you enforce by hand |
| Storage / handoffs | SQLite blobs, `.ndjson`, pickles passed file-to-file | **Parquet/Arrow** + a real artifact/data registry | Columnar, typed, portable, queryable; pickles are version-fragile and unsafe |
| Text embeddings | RoBERTa-base, mean-pooled over 3 posts, 32-process batch script | A current `sentence-transformers` / instruction-tuned embedding model; batch inference on GPU with a serving runtime | Better representations; far less bespoke multiprocessing |
| Model | Dense cross-feature MLP (`LinearNet`), pointwise BCE | Two-tower bi-encoder with a **pairwise/listwise ranking loss**; cross-encoder only for re-ranking a shortlist | Objective matches the NDCG/MRR you report; tower embeddings enable ANN retrieval |
| Serving / retrieval | Score *every* eligible×active pair with the cross-encoder | Precompute candidate embeddings → **ANN index** (FAISS/ScaNN), retrieve then re-rank | Scales past brute-force pair scoring |
| Experiments | `config_gen.py` emits hundreds of JSON configs + sbatch scripts | **Experiment tracker + sweep agent** (W&B/MLflow + Optuna/Ray Tune) | Provenance, dashboards, smarter search than grid |
| Training loop | Hand-written epoch/validation/checkpoint loop | Lightning / HF `Trainer` / Ray Train | Less boilerplate, standard checkpointing, multi-GPU for free |
| Orchestration | Slurm `.sh` scripts, manual stage ordering, pickled checkpoints | A workflow engine (Airflow/Prefect/Dagster/Ray) with typed stage I/O | Reproducible DAGs, retries, lineage |
| Config | A Python `Config` object with hard-coded `/home/lana/...` paths | `pydantic`/`hydra` config + env-driven paths | Portability off the original cluster |
| Reproducibility | A single global RNG seed (`872`), conda env listed in prose | Pinned lockfile (uv/poetry), seeded per-component, containerized | Bit-reproducible re-runs |

## The deeper modeling point

The single highest-leverage change is the **training objective**. The data is
generated as `(source, target, alt)` triples — a positive and a sampled negative
that share a source — which is *exactly* the input a pairwise ranking loss (BPR,
pairwise hinge, or sampled-softmax cross-entropy) wants. Yet the model trains
with pointwise binary cross-entropy and a 0.5 decision threshold, then is
evaluated with ranking metrics (NDCG, reciprocal rank). Closing that gap — train
the thing you measure — is the change most likely to move the numbers, and the
plumbing to do it (the negatives) is already there. The code's own comments
gesture at this (`evaluation.py` muses about BPR; a comment notes "learning the
dot product is notoriously hard").

The second point is **architecture for serving**. The deployed model is a
cross-encoder: it needs both the source and candidate features in the same
forward pass, so producing recs means scoring every eligible×active pair. That's
fine for a study with a bounded candidate pool, but it doesn't scale. The
half-built `LearnedSimNet`/`ConcatNet` two-tower models point the right way:
encode candidates independently and offline, build an ANN index, retrieve a
shortlist, and (optionally) re-rank the shortlist with a heavier cross-encoder.
This is the standard modern retrieval pattern and the codebase was already
reaching toward it.

## Known sharp edges (documented in code)

These are called out at their source in [data-pipeline.md](data-pipeline.md) and
[modeling.md](modeling.md); summarized here so they're not a surprise:

- The test-time target fallback picks "most recently joined eligible author"
  when none is active, and the comment admits *"random might literally be
  better"* (`reccontext.py:165`). Metadata records when this fired
  (`test_target_usp_adjustment`).
- Amp (reaction) timestamps are **reconstructed** from a delay distribution, so
  amp-recency features are approximate (`data.py`).
- A feature cache is resized mid-run with a `FIXME is this reasonable?`
  (`triple_generation.py:202`), and the reuse cache "basically doesn't do
  anything" outside coverage generation (`feature_extraction.py:64`).
- `replace_config()` warns in its own docstring that it won't do what you expect.
- Early stopping is a hard-coded train-loss threshold (`< 0.001`), unrelated to
  generalization.

See also the **"Fixed bugs during deployment"** section of the top-level
[README](../README.md): a few real bugs (an activity time-elapsed bimodality, a
pre-2018 comment timezone bug, and a feature-preprocessing bug dropping source
features on ~12% of post-July-2020 training data) were caught and corrected for
the offline results in the paper. That section is a good model of the kind of
honesty research code should carry — these docs try to extend it.

## What aged well

It's worth saying plainly, because it's the reason the repo is worth reading:

- **Leakage discipline.** The streaming replay makes temporal correctness
  structural, not aspirational. A lot of "modern" pipelines get this *wrong*.
- **A clean temporal train/test split.** Always predicting the future.
- **Feature deduplication by content hash** — a genuinely nice space optimization
  for a combinatorial pair space.
- **Coverage as a first-class metric.** Asking "can we even reach most eligible
  authors, or do recs pile onto a popular few?" is exactly the right question for
  a social-support intervention, and many recommender evaluations omit it.
- **Honest, self-deprecating comments.** The code tells you where the bodies are
  buried. That's rarer than it should be.
