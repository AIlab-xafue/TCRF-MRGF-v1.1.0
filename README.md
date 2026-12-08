# TCRF-MRGF for Financial Distress Prediction

The package starts from the prepared quarterly panel, financial features, two technology-conditioned risk factors (TCRF), and frozen Patent and IPC graphs. It includes training code and archived results for the formal experiments, the TCRF cross-model experiment, and the five-definition sensitivity experiment.

## Data download

The dataset is hosted on Baidu Netdisk. Open [Baidu Netdisk link.txt](data/Baidu%20Netdisk%20link.txt) for the download link and any access instructions.

Download the dataset and extract it if it is archived. Replace the placeholder `data/` directory with the downloaded data, preserving its subfolders. For example, `data/metadata/labels.csv` and `data/model_input/node_features.csv` should be directly accessible from the repository root. Set up the data before running the verification or training commands below.

## Setup and offline checks

Use Python 3.13 and install the dependencies with `python -m pip install -r requirements.txt`. The reference environment used CPU PyTorch. Run these checks from the extracted package root:

```sh
python scripts/verify_release.py
python scripts/verify_supplements.py
```

The checks read the local assets without fitting models. Supplement verification checks file digests, label reconstruction, the common-support sample keys, archived predictions and metrics, and paired statistics. The training commands below write new runs under `outputs/`; the archived results are under `results/`. Archived model weights are omitted.

## Formal experiments

The panel contains 146 firms and 3,504 firm-quarter observations from 2018Q4 through 2024Q3. Each row is keyed by `firm_id` and `feature_quarter`. The target is distress in the following quarter. The fixed split has 2,336 training, 584 validation, and 584 test observations. See [the data schema](docs/data_schema.md).

The release includes the overall model comparison, module ablation, model and graph design comparisons, and the full-graph node feature comparison. The relations are kept separate, and the self-loops remain in the configurations without inter-firm propagation.

| Configuration | Finance25 | TCRF | External Patent and IPC aggregation |
| --- | --- | --- | --- |
| M0 | Yes | No | No |
| M1 | Yes | Yes | No |
| M2 | Yes | No | Yes |
| M3 | Yes | Yes | Yes |

All four GAT configurations retain the 27-dimensional input interface. The two risk slots are zeroed when TCRF is disabled. The model uses Adam and training-set class-weighted BCE. Checkpoints minimize validation weighted BCE. The final threshold maximizes validation F1, then accuracy, then favors the lower threshold on the 0.05 to 0.95 grid with step 0.01. The formal seeds are 1, 7, 11, 17, 21, 33, 42, 77, 1001, and 2024.

Run `python scripts/run_full_pipeline.py` to validate and train the formal comparisons. See [the node feature comparison instructions](docs/node_feature_comparison.md) for that experiment.

## TCRF cross-model applicability

The experiment pairs Finance25 and Finance25 plus TCRF under the Q10 label for LR, SVM, XGBoost, MLP, 1D-CNN, LSTM, and GRU. Both configurations for each model use the same sample keys and model-specific training and validation rules. LR, SVM, XGBoost, and MLP use all 2,336 training samples. The three sequence models use four quarterly observations per input. Their common-support comparison uses the 1,898 training samples with complete four-quarter inputs for both configurations. Both data protocols retain the same 584 validation and 584 test samples. Compare TCRF gains within each model and its sample protocol.

The 14 configurations and 140 archived seed records report precision, recall, F1, and accuracy. The release includes paired gains, F1 statistics, and validation and test predictions. Deterministic repeats are documented in the statistical results. For a new run:

```sh
python scripts/run_cross_model_transfer.py --output outputs/cross_model_transfer
```

## Distress-definition sensitivity

The experiment applies Q05, Q08, Q10, Q12, and Q15 to the same panel and evaluates M0 through M3 with the same relation-aware GAT and the ten fixed seeds. A firm-quarter is positive when its target-quarter net profit is negative and at least one of revenue growth, operating cash flow growth, or the current ratio is at or below its target-quarter cross-sectional quantile. The feature matrices, graph, and split stay fixed. Each definition supplies its own supervised labels and training-set positive weight. The checkpoint and threshold protocols follow the formal GAT experiment.

The archive contains 200 seed records, comprising 120 retained Q05, Q10, and Q15 runs and 80 Q08 and Q12 runs. It reports precision, recall, F1, accuracy, ROC-AUC, trapezoidal PR-AUC, and G-mean. Average precision is stored separately. ROC-AUC and PR-AUC use predicted probabilities, and G-mean uses the validation-selected threshold.

The analysis reports five seed-paired module contrasts per definition. The fifteen comparisons of M1, M2, and M3 against M0 form the sensitivity F1 test family. The paired t-test and Wilcoxon p-values receive separate Holm corrections. The formal Q10 ablation statistics retain their original two families of three and two contrasts. All seed-based comparisons use fixed test samples.

Run the following command to train Q08 and Q12. Add `--quantiles 5 8 10 12 15` to run all five definitions.

```sh
python scripts/run_distress_sensitivity.py --output outputs/distress_sensitivity
```

## Package contents

- `configs/`, `src/`, and `scripts/` contain the model and experiment code.
- `data/` provides the download link. The downloaded dataset contains the model inputs, metadata, prepared graphs, and supplementary labels and sequences.
- `results/` contains formal and supplementary summaries, saved predictions for the new experiment groups, and paired statistics. The sensitivity folder includes two PDF figures.
- `docs/` contains schemas, experiment notes, and manifests.
