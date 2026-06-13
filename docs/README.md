# HealthBlogRec — Developer Documentation

This folder is a guided tour of the HealthBlogRec codebase, written for the
reader who has the [arXiv paper](https://arxiv.org/abs/2209.04973) open in one
tab and the source in another, and is trying to understand *how the choices in
the paper map onto the code*.

It is intentionally heavy on diagrams and light on prose. The code itself has
reasonable docstrings in the places that matter; what was missing — and what
these documents try to provide — is the **bird's-eye view**: how the pieces fit
together, why they're shaped the way they are, and where the sharp edges are.

> ⚠️ **This is research code from 2021.** It was written to run one study on one
> cluster (the University of Minnesota's MSI) and to be re-run a handful of times
> for paper revisions. It is *not* a library, it is *not* deployable as-is, and
> several decisions that look strange today were reasonable given the deadline,
> the data, and the tooling of the time. Throughout these docs, call-outs marked
> **🕰️ Modern take** flag places where current practice would steer you
> somewhere else. They are not bug reports — they are orientation for anyone
> trying to learn from or revive this work.

## Where to start

Read in this order:

1. **[glossary.md](glossary.md)** — the vocabulary. The code is dense with
   domain-specific terms (*USP*, *initiation*, *eligible* vs *existing* vs
   *active*, *triple*, *coverage*). Nothing else makes sense until these click.
2. **[architecture.md](architecture.md)** — the whole system on one page, plus
   the two entry points (`gen.py`, `predict.py`) and how an offline experiment
   flows end to end.
3. **[data-pipeline.md](data-pipeline.md)** — the heart of the project: the
   streaming "replay history one interaction at a time" simulation in
   `cbrec.triple_generation` that turns raw CaringBridge activity into training
   triples and test/prediction contexts.
4. **[modeling.md](modeling.md)** — the feature vector, the model zoo
   (`LinearNet`, `SimNet`, `ConcatNet`, `LearnedSimNet`, `InteractionNet`), the
   training loop, the baselines, and how offline evaluation is run at scale.
5. **[modernization.md](modernization.md)** — a consolidated, candid list of
   "what would you do differently today," collected so it doesn't clutter the
   reference docs.

## The one-paragraph summary

HealthBlogRec recommends *peer health blogs* (CaringBridge sites) to people who
write their own. The core modeling task is framed as: given a **source** author
who is about to reach out to a new site (an **initiation**), can we rank the pool
of **candidate** authors so the one they actually reached out to (the **target**)
floats to the top? The system learns from history by replaying years of
CaringBridge interactions in timestamp order, snapshotting the network/activity
state at each real initiation, and emitting a `(source, target, sampled
non-target)` **triple**. Each user/site pair is encoded as network features +
recent-activity features + a RoBERTa embedding of their recent journal updates.
A small MLP scores `(source, candidate)` pairs; the trained model was used to
send weekly recommendation emails during a 2021 field study.

## Map of the repository

```
HealthBlogRec/
├── src/
│   ├── gen.py / predict.py        # thin entry points → cbrec.triple_generation / cbrec.prediction
│   ├── *.sh                       # Slurm batch scripts for the MSI cluster
│   ├── cbrec/                     # the recommendation package (see data-pipeline.md, modeling.md)
│   │   ├── triple_generation.py   # the streaming history-replay simulation (the core)
│   │   ├── reccontext.py          # one recommendation event (source → candidates [→ target])
│   │   ├── feature_extraction.py  # USP → feature vector, + async DB writer
│   │   ├── eligibility.py         # who counts as existing / eligible
│   │   ├── network.py             # the interaction graph (indegree/outdegree/component)
│   │   ├── recentActivityCounter.py / timeAwareDict.py  # time-windowed activity counts
│   │   ├── featuredb.py           # SQLite storage of feature arrays / triples / contexts
│   │   ├── evaluation.py / coverage.py  # baselines, ranking metrics, coverage
│   │   ├── text/                  # RoBERTa journal embeddings in SQLite
│   │   ├── modeling/              # the PyTorch models, training, and offline eval
│   │   └── experiment/            # generates hyperparameter-sweep configs + Slurm scripts
│   ├── cbsend/                    # composes and sends the weekly recommendation emails
│   └── extract/                   # MongoDB BSON dumps → flattened ndJSON
├── notebook/                      # analysis & experimentation (outputs/IDs scrubbed)
├── data/                          # small sample data artifacts
├── design/                        # email mockups
└── figures/                       # figures used in the paper
```

See the top-level [README](../README.md) for citation, study history, the conda
environment, and the list of bugs caught during deployment.
