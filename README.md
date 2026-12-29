# NeurEngine End-to-End Evaluation

This repository reproduces the end-to-end evaluation of NeurEngine (Chapter 6 of the PhD thesis *Towards an Efficient ML-based Data System*). NeurEngine runs ML-based analytical queries inside the database with three components:

- **NeurQO** optimizes relational processing, here the feature joins.
- **NeurMO** selects the model when the query does not specify one.
- **NeurRT** executes the ML tasks next to the relational operators. In this evaluation it contributes prediction pushdown, feature caching, and batched data streaming.

The evaluation runs five queries over three multi-table databases:

| Query | Database | Prediction target |
|---|---|---|
| `avito_1`, `avito_3`, `avito_7` | Avito (advertising) | CTR of an advertisement over the next 1, 3, and 7 days |
| `event` | RelBench Event (social events) | user attendance |
| `hm` | RelBench H&M (retail) | item sales |

Each query has a relational processing stage, which builds a feature table with SQL that includes multi-hop joins, and an ML processing stage, which is a `PREDICT` subquery.

- **Experiment 1:** the user specifies the model, `TRAIN tabpfn ON ...`. It measures end-to-end time (Figure 6.1, Table 6.1).
- **Experiment 2:** the user specifies no model, `TRAIN ON ...`, and NeurMO selects one within a time budget. It compares the quality of the selected model (Figure 6.2).

## What is where

- **Docker image** (release assets of this repository). It holds no experiment code. It contains:
  - NeurDB, a fork of PostgreSQL 16.3, compiled with the NeurQO optimization primitives, the `PREDICT` operator, and the extensions `nr_ext`, `nr_pipeline`, `pg_hint_plan`, and `pg_lip_bloom`;
  - the AI engine server, with TabPFN and the NeurMO search;
  - three NeurQO policy servers with the trained checkpoint;
  - the TabPFN checkpoint;
  - the three databases `avito`, `rel_event`, and `rel_hm`.
- **This repository:**
  - `e2e/`: experiment drivers. `run_all.sh` runs Experiment 1 and `run_exp2.sh` runs Experiment 2.
  - `workloads/`: the SQL of the five queries. `data_prep/` holds the scripts that loaded the databases; the image already contains their output.
  - `results/thesis/`: the measurements behind the thesis figures. `results/arch_pool/` holds the 35-architecture pool of Experiment 2.
  - `plots/`: the plot scripts of Figures 6.1 and 6.2.
  - `engine/`: the engine changes, as patches against `neurdb/neurdb@168db920`.
  - `docker/`: the files used to build the image.

## Requirements

- Linux x86-64 with one NVIDIA GPU. The thesis used an RTX 3090 with 24 GB.
- Docker with the NVIDIA Container Toolkit (`docker run --gpus` must work).
- About 32 GB of memory for the container. PostgreSQL uses `shared_buffers = 8GB`.
- About 30 GB of free disk space: about 6 GB for the downloaded archive (three parts) and about 20 GB for the loaded image.

## 1. Download and load the image

The image archive is split into parts of at most 1.9 GB, because GitHub limits release assets to 2 GiB.

```bash
git clone https://github.com/NLGithubWP/neurengine-e2e.git
cd neurengine-e2e
mkdir -p ~/Downloads/neurengine-image && cd ~/Downloads/neurengine-image
gh release download v1.0 -R NLGithubWP/neurengine-e2e     # or download every asset in the browser
sha256sum -c SHA256SUMS                                     # every line must end with OK
cat neurengine-e2e-image.tar.gz.part* | docker load         # creates neurengine-e2e:release
```

## 2. Start the container

Run this from the repository root. The repository is mounted at `/workspace`. The experiments run in the container as user `neurdb` (uid 1000) and write to `results/` and `plots/`. If your own uid is not 1000, first make these two folders writable:

```bash
chmod -R a+rwX results plots
```

Then start the container:

```bash
docker run -d --name neurengine --gpus '"device=0"' --shm-size 8g \
  -v "$PWD":/workspace neurengine-e2e:release
docker logs -f neurengine
```

Wait for the line `NeurEngine ready`. The container starts:
- PostgreSQL on port 5432;
- the AI engine on port 8090;
- one NeurQO policy server per database: `avito` on 8091, `rel_event` on 8089, and `rel_hm` on 8088.

All experiments connect from inside the container. Do not publish port 5432 on a public interface, because the database accepts connections without a password. If you need it on the host, use `-p 127.0.0.1:25432:5432`.

## 3. Run the experiments

```bash
docker exec neurengine bash /workspace/e2e/run_all.sh     # Experiment 1, about 1.5 hours
docker exec neurengine bash /workspace/e2e/run_exp2.sh    # Experiment 2 on the shipped pool, a few minutes
```

Both write to `results/run/`. `run_all.sh` writes three files:
- `prep.csv`: time of every relational processing step;
- `digest.csv`: checksums showing that both configurations build the same feature tables;
- `fm.csv`: the `PREDICT` time and the MAE on the candidate rows.

`run_exp2.sh` writes `e2e_ms_val.json`.

To retrain the pool of Experiment 2 instead of using `results/arch_pool/`, run `run_exp2.sh /workspace/results/run --rebuild-pool` after `run_all.sh`. This takes a few hours on one GPU.

**Configurations.** `base` and `ne` run on the same engine and the same AI engine, so both use the same models:

| | NeurQO | Feature cache | Prediction pushdown |
|---|---|---|---|
| `base` (PostgreSQL behavior) | off | off: each Avito query rebuilds the shared rollups and the point-in-time feature cache | off |
| `ne` (NeurEngine) | on (`SET neurqo = on`) | on: the shared tables are built once and read by the three Avito queries | on (`nr_predict_pushdown = on`): the candidate filter applies only to the rows to be predicted; all labeled rows still form the model's context |

## 4. Plot

```bash
docker exec -e E2E_DATA=/workspace/results/run neurengine \
  /code/neurdb-dev/.venv/bin/python /workspace/plots/plot_e2e_exp.py      # Figure 6.1 and Table 6.1
docker exec -e E2E_DATA=/workspace/results/run neurengine \
  /code/neurdb-dev/.venv/bin/python /workspace/plots/plot_e2e_ms_val.py   # Figure 6.2
```

Without `E2E_DATA`, the scripts plot the thesis measurements in `results/thesis/`. The figures are written to `plots/`.

## Notes

- **Timing.** End-to-end times depend on the CPU, the GPU, and the load on the machine. The thesis reports the mean of two runs after a warm-up run. Speedups are more stable than absolute times. On H&M, where inference dominates, a shared GPU slows both systems.
- **Same predictions.** Both configurations return the same predictions. The MAE agrees to within 0.1%, and the difference comes from TabPFN's mixed-precision arithmetic on the GPU.
- **Experiment 2 is simulated on the pool.** Following the NAS benchmarks, every architecture of the pool is trained once per query. Each search then runs its own algorithm but looks up the recorded training curves and times instead of retraining. `e2e/sim_search.py` documents the three searches:
  - training-based selection;
  - EA-NAS;
  - NeurMO, with M/K = 30, U = 2, and η = 3.
- **Prototype scope.**
  - The feature cache is realized by the driver: shared tables are materialized once and reused.
  - The three NeurQO policy servers load the same checkpoint, each with the catalog of its database, and run on the CPU.
  - Each database session is bound to the policy server of its database through `neurqo.server_url`.
  - NeurMO's filtering and refinement run in the AI engine on the GPU.
- **Engine source.** `engine/` holds the changes against `neurdb/neurdb@168db920` (branch `dev`): one patch for the modified files and one for the new files, including the NeurMO model of the AI engine. The NeurQO policy server in the image is built from the NeurQO repository at commit `619af3517` plus local changes, and is found at `/code/neurdb-dev/build/neurqo_runtime`.
