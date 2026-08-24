# Adversarial Defense Framework

M.Tech dissertation project: **Detection and Defense Framework Against Adversarial Attacks on Image Classification Systems**.

## Overview

This project trains a ResNet18 classifier on CIFAR-10, generates adversarial examples (FGSM, PGD), detects attacks, applies adversarial training as a defense, and visualizes results in a Streamlit dashboard.

## Setup

```bash
cd adversarial-defense
python -m venv .venv
source .venv/bin/activate        # macOS / Linux
pip install -r requirements.txt
```

## Verify Installation (Step 0 + 1)

```bash
python main.py
```

This loads `config/config.yaml`, sets up logging, selects the compute device (MPS on Apple M3), and creates output directories.

## Verify Data Loading (Step 2.5)

```bash
python scripts/verify_data.py
```

Downloads CIFAR-10 (first run only), loads train/test batches, prints shapes and labels, saves:
- `outputs/graphs/cifar10_sample_grid.png` — sample images
- `outputs/results/data_verification.json` — verification report

> **macOS note:** If download fails with an SSL error, run  
> `/Applications/Python 3.x/Install Certificates.command`  
> (or use Homebrew Python), then retry.

## Project Structure

```
config/          → configuration (config.yaml)
data/            → CIFAR-10 loading and transforms
models/          → ResNet18, training, checkpoints
attacks/         → FGSM and PGD attacks
detection/       → adversarial sample detection
defense/         → adversarial training
evaluation/      → metrics, evaluation, plots
dashboard/       → Streamlit app
utils/           → config loader, logger, device, seed
scripts/         → run individual pipeline steps
outputs/         → checkpoints, logs, results (gitignored)
```

## Development Status

| Step | Module              | Status     |
|------|---------------------|------------|
| 0–1  | Scaffold + utils    | Done       |
| 2    | Data                | Done       |
| 2.5  | Verify data         | Done       |

> **First run:** CIFAR-10 download is ~170 MB and may take a few minutes.  
> Wait until you see `Verification report saved`.
| 3–4  | Model + train       | Done       |
| 5–7  | Evaluation          | Done       |
| 8–10 | Attacks             | Done       |
| 11–12| Detection           | Done       |
| 13–15| Defense             | Pending    |
| 16–17| Dashboard + main    | Pending    |

## Run Commands

```bash
python scripts/train.py
python scripts/evaluate.py
python scripts/attack.py
python scripts/detect.py
python scripts/defend.py          # not yet implemented
streamlit run dashboard/app.py    # not yet implemented
```

## Tech Stack

- Python 3.12
- PyTorch / Torchvision
- CIFAR-10, ResNet18
- FGSM, PGD, Adversarial Training
- Streamlit
