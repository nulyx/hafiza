<div align="center">

<img src="docs/banner.svg" alt="HAFIZA" width="100%">

**H**ippocampal **A**trophy **F**ocused **I**ntelligent **Z**one **A**nalysis<br>
*(Turkish: **H**ipokampal **A**trofi **F**arkındalığı için **İ**leri **Z**ekâ **A**nalizi)*<br>
A lightweight 3D deep learning project for detecting Alzheimer's disease from brain MRI scans.

[Türkçe](README.md) · **English**

![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-e8b26a?style=flat-square&labelColor=1e1e24&logo=python&logoColor=e8b26a)
![PyTorch](https://img.shields.io/badge/PyTorch-2.6%2B-e06c75?style=flat-square&labelColor=1e1e24&logo=pytorch&logoColor=e06c75)
![Model: 3D CNN](https://img.shields.io/badge/model-3D%20CNN-cba6f7?style=flat-square&labelColor=1e1e24)
![Data: 3D MRI](https://img.shields.io/badge/data-3D%20MRI-89b4fa?style=flat-square&labelColor=1e1e24)
![Status: in development](https://img.shields.io/badge/status-in%20development-8fb573?style=flat-square&labelColor=1e1e24)

[How it works](#how-it-works) · [Approach](#approach) · [Results](#results) · [Data](#data) · [Installation](#installation) · [Usage](#usage) · [Roadmap](#roadmap)

</div>

> [!WARNING]
> This project is for research and educational purposes only. It cannot be used for medical diagnosis.

## How it works

**An MRI scan goes in → the model inspects it in 3D → it predicts "cognitively normal" or "Alzheimer's disease".** Below, the left view shows the volume given to the model, and the right view rotates the regions that most strongly influenced its decision.

<table>
<tr>
<th align="center"><img src="docs/icons/hippocampus.svg" width="16" height="16" alt="" align="top"> Hippocampus model</th>
<th align="center"><img src="docs/icons/brain.svg" width="16" height="16" alt="" align="top"> Whole-brain model</th>
</tr>
<tr>
<td><a href="docs/views/README.md#hipokampus-modeli"><img src="docs/views/hippocampus.gif" alt="Hippocampus model: input on the left, decision heatmap on the right" width="100%"></a></td>
<td><a href="docs/views/README.md#bütün-beyin-modeli"><img src="docs/views/brain.gif" alt="Whole-brain model: input on the left, decision heatmap on the right" width="100%"></a></td>
</tr>
<tr>
<td align="center">Inspects the memory region<br>Detected <b>84%</b> of patients and <b>63%</b> of healthy controls</td>
<td align="center">Inspects the entire brain<br>Detected <b>81%</b> of patients and <b>50%</b> of healthy controls</td>
</tr>
<tr>
<td align="center"><a href="docs/views/README.md#hipokampus-modeli"><img src="docs/icons/view3d.svg" width="16" height="16" alt="" align="top"> <b>Explore interactively in 3D</b></a></td>
<td align="center"><a href="docs/views/README.md#bütün-beyin-modeli"><img src="docs/icons/view3d.svg" width="16" height="16" alt="" align="top"> <b>Explore interactively in 3D</b></a></td>
</tr>
</table>

<sub>Yellow and white regions contribute most strongly to the decision. The brain shown is the public MNI152 template rather than a real individual. Each map is averaged across 444 people and indicates where the model looks, not proof of pathology.</sub>

## Approach

The hippocampus is a small memory-related brain structure that shrinks early in Alzheimer's disease. HAFIZA's primary model therefore focuses strictly on this region. To test this design choice, a second model with the exact same architecture was trained on the **whole brain**.

| | <img src="docs/icons/hippocampus.svg" width="16" height="16" alt="" align="top"> Hippocampus model | <img src="docs/icons/brain.svg" width="16" height="16" alt="" align="top"> Whole-brain model |
| --- | :---: | :---: |
| Region of interest | Both hippocampi and surroundings | Entire brain |
| Voxel resolution | 1.5 mm | 3 mm |
| Parameters | ~519K | ~519K |
| Training data and folds | Identical | Identical |

```mermaid
flowchart LR
    A["◈ <b>MRI</b><br>778 scans"] --> B["◎ <b>Deduplication</b><br>444 people"]
    B --> C["▣ <b>Crop</b><br>hippocampus box"]
    B --> H["◇ <b>Downsample</b><br>whole brain, 3 mm"]
    C --> D["◫ <b>Split</b><br>person-level 5-fold"]
    H --> D
    D --> E["△ <b>Baseline</b><br>logistic regression"]
    D --> F["◈ <b>Hippocampus model</b><br>3D CNN"]
    D --> I["◇ <b>Whole-brain model</b><br>3D CNN"]
    E --> G["⬡ <b>External test</b><br>independent hospital"]
    F --> G
    I --> G
    classDef veri fill:#1e1e24,stroke:#89b4fa,stroke-width:2px,color:#e6e6ea
    classDef islem fill:#1e1e24,stroke:#cba6f7,stroke-width:2px,color:#e6e6ea
    classDef hazir fill:#1e1e24,stroke:#8fb573,stroke-width:2px,color:#e6e6ea
    class A,B veri
    class C,D,H islem
    class E,F,G,I hazir
```

| Feature | Purpose |
| --- | --- |
| <img src="docs/icons/hippocampus.svg" width="16" height="16" alt="" align="top"> **Hippocampus-focused** | A 96×72×60 mm box covering both hippocampi — roughly 1/14th of the full brain |
| <img src="docs/icons/volume3d.svg" width="16" height="16" alt="" align="top"> **True 3D** | Operates directly on the 3D volume instead of isolated 2D slices |
| <img src="docs/icons/symmetry.svg" width="16" height="16" alt="" align="top"> **Left-right symmetry** | One shared encoder reads both hemispheres (mirroring the right half), then compares their mean and asymmetry |
| <img src="docs/icons/lightweight.svg" width="16" height="16" alt="" align="top"> **Lightweight model** | ConvNeXt V2 blocks, 3D sinusoidal coordinates, and a fused attention layer totaling ~519K parameters |
| <img src="docs/icons/people.svg" width="16" height="16" alt="" align="top"> **Person-level folds** | The same individual never appears in both training and test splits |
| <img src="docs/icons/dedup.svg" width="16" height="16" alt="" align="top"> **Duplicate matching** | 109 individuals appearing under multiple IDs across OASIS-1 and OASIS-2 were matched by image similarity and merged |

## Results

The task is separating cognitively normal (CN) scans from Alzheimer's disease (AD). Metrics are person-weighted 5-fold cross-validation averages.

**Current dataset (OASIS and BrainLat, 444 people)**

| Model | Balanced accuracy | AUC | AD sensitivity | CN sensitivity |
| --- | :---: | :---: | :---: | :---: |
| Age, sex, intracranial volume | 58.6% | 0.610 | 60.5% | 56.7% |
| <img src="docs/icons/baseline.svg" width="16" height="16" alt="" align="top"> **Baseline model** (above + box fluid fraction) | **70.3%** | **0.778** | **69.5%** | **71.1%** |
| <img src="docs/icons/hippocampus.svg" width="16" height="16" alt="" align="top"> Hippocampus model (3D CNN) | 73.4% | 0.820 | 84.2% | 62.7% |
| <img src="docs/icons/brain.svg" width="16" height="16" alt="" align="top"> Whole-brain model (3D CNN) | 65.6% | 0.743 | 81.3% | 49.9% |

The hippocampus model achieved the strongest score, though its margin over the baseline is not yet statistically conclusive (95% CI for AUC difference: -0.002 to 0.085). Its primary weakness was flagging roughly 37% of healthy controls as AD.

The whole-brain model trailed the hippocampus model and fell below the baseline, with higher validation loss in all 5 folds (mean 0.626 vs 0.521). This does not prove the rest of the brain lacks signal: it was provided at half resolution, and learning from a larger volume with limited subjects is harder.

**AUC by dataset**

| Model | OASIS | BrainLat | External test (Spain, 52 people) |
| --- | :---: | :---: | :---: |
| <img src="docs/icons/baseline.svg" width="16" height="16" alt="" align="top"> Baseline model | 0.765 | 0.803 | 0.795 |
| <img src="docs/icons/hippocampus.svg" width="16" height="16" alt="" align="top"> Hippocampus model | 0.774 | 0.857 | 0.871 |
| <img src="docs/icons/brain.svg" width="16" height="16" alt="" align="top"> Whole-brain model | 0.669 | 0.777 | 0.844 |

The external cohort contains only 17 healthy controls, making external estimates noisy. All three models detected 97% of external AD patients, while the two 3D CNNs identified 41% of controls and the baseline identified 12%.

**Where the models look**

- **Hippocampus model** concentrates on the bilateral hippocampal regions, peaking over the left hippocampus.
- **Whole-brain model** focuses around the central fluid cavities (ventricles) rather than the hippocampus — ventricles expand with atrophy, but also with normal aging.

**First release (OASIS only, 239 people)**

| Model | Balanced accuracy | AUC | Status |
| --- | :---: | :---: | :---: |
| Age, sex, intracranial volume | 52.1% | 0.562 | <img src="docs/icons/check.svg" width="16" height="16" alt="Completed" align="top"> |
| Above + box fluid fraction | 69.4% | 0.761 | <img src="docs/icons/check.svg" width="16" height="16" alt="Completed" align="top"> |
| First 3D CNN ([v0.1.0](https://github.com/nulyx/hafiza/releases/tag/v0.1.0)) | 69.9% | 0.791 | <img src="docs/icons/check.svg" width="16" height="16" alt="Completed" align="top"> |

> [!NOTE]
> Random guessing yields 50% balanced accuracy and 0.5 AUC. The bold row is the benchmark bar the 3D CNN must surpass.
> The first 3D CNN matched its baseline within fold variance (~8 percentage points) and cannot be directly compared to the current multi-cohort results.

## Data

Scans from subjects aged 60 and older are drawn from three open datasets requiring no registration or application.

| Dataset | AD | CN | Size | Usage | License |
| --- | :---: | :---: | :---: | --- | --- |
| [Radiata](https://huggingface.co/datasets/radiata-ai/brain-structure) (OASIS-1 & OASIS-2, USA) | 130 | 123 | 1.2 GB | Train & CV test | Dataset terms |
| [BrainLat](https://doi.org/10.7303/syn51549340) (Latin America), via [FOMO260K](https://huggingface.co/datasets/FOMO-MRI/FOMO260K) | 107 | 98 | 3.6 GB | Train & CV test | CC0 |
| [Zenodo 3935636](https://zenodo.org/records/3935636) (Spain) | 35 | 17 | 0.5 GB | External test only | CC BY 4.0 |

Counts represent unique individuals (14 OASIS participants converted over time and appear in both columns, totaling 239 people). In BrainLat, only scanners with at least 10 AD and 10 CN subjects aged 60+ are kept to avoid scanner confounding; see [METHODS.md](METHODS.md).

For brain-age pretraining, two additional open CC0 healthy-aging datasets are supported ([Precision Aging Network](https://openneuro.org/datasets/ds007522) — 796 people and [Dallas Lifespan](https://openneuro.org/datasets/ds004856) — 298 people, aged 60+). They are stored separately under `data/pretrain/` and are never mixed into AD/CN folds as controls.

Raw and processed datasets are not stored in this repository (`data/` is git-ignored). Each dataset remains subject to its own license terms.

## Installation

Requires Python 3.12 or newer.

**1. Clone the repository**

```sh
git clone https://github.com/nulyx/hafiza.git
cd hafiza
python -m venv .venv
```

**2. Install PyTorch**

| Machine | Command |
| --- | --- |
| CPU only | `.venv/bin/pip install torch --index-url https://download.pytorch.org/whl/cpu` |
| NVIDIA GPU | `.venv/bin/pip install torch` |

**3. Install the package and tools**

```sh
.venv/bin/pip install -e ".[dev,colab]"
```

**4. Sign in to Google Colab** (once)

```sh
.venv/bin/colab sessions
```

## Usage

Run commands from the repository root in order:

| Command | Description |
| --- | --- |
| `.venv/bin/python scripts/data/prepare_data.py` | <img src="docs/icons/download.svg" width="16" height="16" alt="" align="top"> Downloads and preprocesses AD/CN datasets on Colab and pulls processed arrays locally |
| `.venv/bin/python scripts/data/prepare_pretrain.py` | <img src="docs/icons/download.svg" width="16" height="16" alt="" align="top"> Prepares healthy brain-age pretraining data (Precision Aging + Dallas Lifespan) on Colab |
| `.venv/bin/python scripts/train/train_baseline.py` | <img src="docs/icons/baseline.svg" width="16" height="16" alt="" align="top"> Trains and evaluates the logistic regression baseline locally |
| `.venv/bin/python scripts/train/pretrain_hippocampus.py` | <img src="docs/icons/pretrain.svg" width="16" height="16" alt="" align="top"> Pretrains the hippocampus 3D CNN on brain-age regression on Colab |
| `.venv/bin/python scripts/train/pretrain_brain.py` | <img src="docs/icons/pretrain.svg" width="16" height="16" alt="" align="top"> Pretrains the whole-brain 3D CNN on brain-age regression on Colab |
| `.venv/bin/python scripts/train/train_hippocampus.py` | <img src="docs/icons/hippocampus.svg" width="16" height="16" alt="" align="top"> Trains the hippocampus model on Colab (add `--pretrained auto` to fine-tune) |
| `.venv/bin/python scripts/train/train_brain.py` | <img src="docs/icons/brain.svg" width="16" height="16" alt="" align="top"> Trains the whole-brain model on Colab (add `--pretrained auto` to fine-tune) |
| `.venv/bin/python scripts/train/train_stack_hippocampus.py` | <img src="docs/icons/stack.svg" width="16" height="16" alt="" align="top"> Combines hippocampus MRI logits with age, sex, and head volume locally (Option B) |
| `.venv/bin/python scripts/train/train_stack_brain.py` | <img src="docs/icons/stack.svg" width="16" height="16" alt="" align="top"> Combines whole-brain MRI logits with age, sex, and head volume locally (Option B) |
| `.venv/bin/python scripts/test/test_baseline.py` | <img src="docs/icons/test.svg" width="16" height="16" alt="" align="top"> Evaluates the baseline locally |
| `.venv/bin/python scripts/test/test_hippocampus.py` | <img src="docs/icons/test.svg" width="16" height="16" alt="" align="top"> Evaluates the hippocampus model on Colab |
| `.venv/bin/python scripts/test/test_brain.py` | <img src="docs/icons/test.svg" width="16" height="16" alt="" align="top"> Evaluates the whole-brain model on Colab |
| `.venv/bin/python scripts/test/test_stack_hippocampus.py` | <img src="docs/icons/test.svg" width="16" height="16" alt="" align="top"> Evaluates the stacked hippocampus model locally |
| `.venv/bin/python scripts/test/test_stack_brain.py` | <img src="docs/icons/test.svg" width="16" height="16" alt="" align="top"> Evaluates the stacked whole-brain model locally |
| `.venv/bin/python scripts/test/test_all.py` | <img src="docs/icons/benchmark.svg" width="16" height="16" alt="" align="top"> Evaluates all trained models on Colab and prints a single comparison table |
| `.venv/bin/python scripts/test/view_hippocampus.py` | <img src="docs/icons/view3d.svg" width="16" height="16" alt="" align="top"> Opens an interactive 3D decision heatmap for the hippocampus model |
| `.venv/bin/python scripts/test/view_brain.py` | <img src="docs/icons/view3d.svg" width="16" height="16" alt="" align="top"> Opens an interactive 3D decision heatmap for the whole-brain model |
| `.venv/bin/python scripts/test/make_gifs.py` | <img src="docs/icons/spin.svg" width="16" height="16" alt="" align="top"> Regenerates the averaged rotating 3D GIFs and interactive HTML views |

Colab commands display live progress bars and safely resume from where they left off if disconnected.

Weights from the first release are available on the [Releases](https://github.com/nulyx/hafiza/releases) page (compatible only with the `v0.1.0` tag due to architecture updates).

<details>
<summary><b>What happens during data preparation</b></summary>

<br>

Everything runs on a Colab T4 GPU machine:

1. Only required scans are extracted from remote archives (5.3 GB total, kept on Colab).
2. Raw scans are skull-stripped (`deepbet`), N4 bias-corrected, tissue-intensity matched, and GPU-aligned to the Radiata MNI template.
3. Poorly aligned scans (template correlation < 0.6) are filtered out and reported.
4. Intra-site duplicate individuals are merged, hippocampus boxes (1.5 mm) and whole brains (3 mm) are saved, and people are stratified into 5 folds.

Processed outputs are downloaded in 5 MB chunks to `data/processed` and the Colab session is closed.

</details>

<details>
<summary><b>How Colab commands work</b></summary>

<br>

Each command opens a named Colab GPU session, uploads code and data in 5 MB chunks, runs the job in the background, downloads outputs, and closes the session automatically.

| Situation | Behavior |
| --- | --- |
| Ctrl+C or network drop | Job keeps running on Colab; re-running the same command reattaches |
| Remote error | Traceback is printed and the session is closed |
| Download failure | Session stays open so re-running retries the transfer |
| Cancel a job | Pass `--stop` to the same command |

</details>

<details>
<summary><b>3D viewer</b></summary>

<br>

Two synchronized-free 3D viewports open in your browser: the cropped input on the left and its HiResCAM influence map on the right, using only the fold model that never saw that person during training.

| Flag | Behavior |
| --- | --- |
| `--label AD` | Pick a random AD scan (`CN` for healthy control) |
| `--scan 12` | Open a specific scan index |
| `--external` | Sample from the external hospital dataset |

</details>

<details>
<summary><b>Development</b></summary>

<br>

| Command | Purpose |
| --- | --- |
| `.venv/bin/ruff check .` | Lint Python source |
| `.venv/bin/ruff format .` | Format Python source |
| `.venv/bin/pytest -m "not model"` | Run fast non-model unit tests |
| `.venv/bin/pytest` | Run the full test suite including neural network tests |

All checks also run automatically via GitHub Actions on pushes to `main` and pull requests.

</details>

<details>
<summary><b>Project layout</b></summary>

<br>

| Folder | Contents |
| --- | --- |
| `scripts/data/` | Data preparation commands |
| `scripts/train/` | Pretraining, training, and stacking commands |
| `scripts/test/` | Evaluation and 3D explainability commands |
| `src/hafiza/data/` | Deduplication, cropping, splitting, and pretraining prep |
| `src/hafiza/data/sources/` | Dataset downloaders (Radiata, BrainLat, Zenodo, OpenNeuro) |
| `src/hafiza/data/process/` | Raw MRI standardization pipeline |
| `src/hafiza/baseline/` | Logistic regression baseline |
| `src/hafiza/stacking/` | Feature-based stacking combining MRI logits and tabular data (Option B) |
| `src/hafiza/evaluation/` | Shared person-weighted metrics and reporting |
| `src/hafiza/models/` | Lightweight 3D CNN + Transformer architecture |
| `src/hafiza/training/` | Pretraining, cross-validation training, calibration, and augmentation |
| `src/hafiza/explain/` | 3D HiResCAM heatmaps, Plotly viewer, and GIF renderer |
| `src/hafiza/remote/` | Google Colab orchestration and chunked transfer |
| `tests/` | Automated test suite |
| `docs/` | Banner, custom SVG icons, and 3D visual assets |
| `data/` | Local datasets and runs (git-ignored) |

</details>

## Roadmap

- [x] Data download and standardization pipeline
- [x] Hippocampus cropping and person-level 5-fold splitting
- [x] Logistic regression baseline
- [x] Lightweight 3D CNN for CN / AD classification
- [x] Multi-cohort open data and external hospital test set
- [x] Whole-brain comparison
- [x] Healthy brain-age pretraining and feature-based stacking (implemented)
- [ ] Surpass the baseline by a clear statistical margin
- [ ] Three-class model including Mild Cognitive Impairment (MCI)

## Documentation

| File | Contents *(written in Turkish)* |
| --- | --- |
| <img src="docs/icons/plan.svg" width="16" height="16" alt="" align="top"> [PLAN.md](PLAN.md) | Planned features |
| <img src="docs/icons/log.svg" width="16" height="16" alt="" align="top"> [DEVLOG.md](DEVLOG.md) | Development log |
| <img src="docs/icons/methods.svg" width="16" height="16" alt="" align="top"> [METHODS.md](METHODS.md) | Data and evaluation methodology |
| <img src="docs/icons/rules.svg" width="16" height="16" alt="" align="top"> [AGENTS.md](AGENTS.md) | Project rules |

## License

Source code is licensed under the [MIT](LICENSE) License. Datasets remain governed by their respective licenses.

Template brain used in visualizations: MNI152, Copyright (C) 1993-2004 Louis Collins, McConnell Brain Imaging Centre, Montreal Neurological Institute, McGill University.
