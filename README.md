# MolFM-Lite: Multi-Modal Molecular Foundation Model

<p align="center">
  <a href="https://arxiv.org/abs/2602.22405">
    <img src="https://img.shields.io/badge/📄%20Read%20the%20Paper-arXiv%3A2602.22405-b31b1b?style=for-the-badge&logo=arxiv&logoColor=white" alt="Read the paper on arXiv">
  </a>
</p>

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.9+](https://img.shields.io/badge/python-3.9+-blue.svg)](https://www.python.org/downloads/)
[![AWS](https://img.shields.io/badge/AWS-SageMaker-orange.svg)](https://aws.amazon.com/sagemaker/)

A context-aware multi-modal molecular foundation model that jointly learns from 1D (SELFIES), 2D (graphs), and 3D (conformer ensembles) representations for molecular property prediction.

## Highlights

- **Multi-modal learning**: Combines 1D sequences, 2D graphs, and 3D structures
- **Conformer ensemble attention**: Captures molecular flexibility with Boltzmann-weighted attention
- **Context conditioning**: Accounts for experimental conditions (assay type, cell line)
- **Modest compute**: the full pipeline in the paper (pre-training, fine-tuning, ablations, baseline re-runs) took about 90 GPU-hours on a single NVIDIA T4, about $47 on AWS spot instances (paper, Table 7)
- **Uncertainty quantification**: MC Dropout for reliable confidence estimation

## Architecture

```
┌─────────────┬─────────────┬─────────────────┐
│  1D Encoder │  2D Encoder │   3D Encoder    │
│ (Transformer)│    (GIN)    │  (SchNet-Lite)  │
└──────┬──────┴──────┬──────┴────────┬────────┘
       │             │               │
       │             │    ┌──────────┴──────────┐
       │             │    │ Conformer Ensemble  │
       │             │    │     Attention       │
       │             │    └──────────┬──────────┘
       │             │               │
       └─────────────┴───────────────┘
                     │
          ┌──────────┴──────────┐
          │  Cross-Modal Fusion │
          │   (Cross-Attention) │
          └──────────┬──────────┘
                     │
          ┌──────────┴──────────┐
          │ Context Conditioning│
          │       (FiLM)        │
          └──────────┬──────────┘
                     │
          ┌──────────┴──────────┐
          │   Prediction Head   │
          │  (with Uncertainty) │
          └─────────────────────┘
```

## Installation

```bash
# Clone repository
git clone https://github.com/Syedomershah99/molfm-lite.git
cd molfm-lite

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install RDKit (if not using conda)
pip install rdkit

# Optional: Install PyTorch Geometric
pip install torch-geometric
```

## Quick Start

### 1. Download Data

```bash
python scripts/download_data.py --datasets zinc250k bbbp bace tox21 lipophilicity
```

### 2. Pre-training

```bash
# Local training (CPU/small GPU)
python scripts/pretrain.py \
    --max-samples 50000 \
    --epochs 30 \
    --batch-size 64 \
    --lr 1e-4

# AWS SageMaker
python scripts/train_sagemaker.py \
    --mode pretrain \
    --bucket your-bucket \
    --spot
```

### 3. Fine-tuning & Evaluation

```bash
python scripts/evaluate.py \
    --checkpoint checkpoints/pretrain/pretrained_model.pt \
    --datasets bbbp bace tox21 lipophilicity \
    --num-seeds 3
```

## Project Structure

```
molfm-lite/
├── configs/
│   └── config.yaml          # Configuration file
├── src/
│   ├── models/
│   │   ├── encoders.py      # 1D, 2D, 3D encoders
│   │   ├── fusion.py        # Cross-modal fusion, context conditioning
│   │   └── molfm.py         # Main model
│   ├── data/
│   │   ├── preprocessing.py # Molecular feature extraction
│   │   ├── dataset.py       # PyTorch datasets
│   │   └── loaders.py       # Data downloading and loading
│   ├── training/
│   │   ├── trainer.py       # Training loops
│   │   └── losses.py        # Loss functions
│   ├── evaluation/
│   │   ├── metrics.py       # Evaluation metrics
│   │   └── benchmarks.py    # MoleculeNet benchmarks
│   └── utils/
│       ├── config.py        # Configuration management
│       ├── aws.py           # AWS utilities
│       └── logging.py       # Logging utilities
├── scripts/
│   ├── pretrain.py          # Local pre-training script
│   ├── evaluate.py          # Evaluation script
│   ├── download_data.py     # Data download script
│   └── train_sagemaker.py   # SageMaker training launcher
├── paper/                   # LaTeX source of the arXiv paper
└── requirements.txt
```

## Results

### MoleculeNet Benchmarks

Numbers below are from the paper ([arXiv:2602.22405](https://arxiv.org/abs/2602.22405), Table 1). MolFM-Lite results are mean ± std over 3 seeds on scaffold splits (80/10/10).

| Dataset | Metric | MolFM-Lite | Best re-run baseline (same splits) | Uni-Mol (published) |
|---------|--------|------------|------------------------------------|---------------------|
| BBBP | ROC-AUC (higher is better) | **0.956 ± 0.001** | 0.894 (GROVER) | 0.916 |
| BACE | ROC-AUC (higher is better) | **0.902 ± 0.006** | 0.878 (GROVER) | 0.885 |
| Tox21 | ROC-AUC (higher is better) | **0.848 ± 0.002** | 0.803 (GEM) | 0.812 |
| Lipophilicity | RMSE (lower is better) | **0.570 ± 0.002** | 0.612 (GEM) | 0.603 |

*Note: Uni-Mol numbers are the figures published in the Uni-Mol paper under its own scaffold protocol, so that comparison is not on identical splits. See the paper for details.*

### Ablation Studies

| Model Variant | BBBP AUC | Impact |
|--------------|----------|--------|
| Full model | 0.956 | Baseline |
| Single conformer | 0.938 | -1.9% |
| 2D only | 0.884 | -7.5% |
| 1D only | 0.872 | -8.8% |
| 3D only | 0.847 | -11.4% |

**Key insight**: Multi-modal fusion provides 7-11% improvement over any single modality.

## AWS Cost Breakdown

From the paper (Table 7). AWS SageMaker ml.g4dn.xlarge (NVIDIA T4), spot pricing $0.526/hr.

| Phase | GPU Hours | Cost |
|-------|-----------|------|
| Pre-training (ZINC250K, 30 epochs) | 8.0 | $4.21 |
| Fine-tuning BBBP (3 seeds) | 3.0 | $1.58 |
| Fine-tuning BACE (3 seeds) | 3.0 | $1.58 |
| Fine-tuning Tox21 (3 seeds) | 4.5 | $2.37 |
| Fine-tuning Lipophilicity (3 seeds) | 3.0 | $1.58 |
| Ablation studies | 40.0 | $21.04 |
| Hyperparameter tuning | 8.0 | $4.21 |
| Baseline re-evaluation | 20.0 | $10.52 |
| **Total** | **~90** | **~$47** |

The model is pre-trained on ZINC250K (about 250K molecules) before fine-tuning.

## Configuration

Edit `configs/config.yaml` to customize:

```yaml
model:
  encoder_1d:
    hidden_dim: 256
    num_layers: 4
  encoder_2d:
    hidden_dim: 256
    num_layers: 4
  encoder_3d:
    hidden_dim: 128
    num_interactions: 3

pretraining:
  batch_size: 128
  num_epochs: 50
  learning_rate: 1e-4
```

## Citation

```bibtex
@article{shah2026molfmlite,
  title={MolFM-Lite: Multi-Modal Molecular Property Prediction with Conformer Ensemble Attention and Cross-Modal Fusion},
  author={Shah, Syed Omer and Ahmed, Mohammed Maqsood and Mohammed, Danish Mohiuddin and Alam, Shahnawaz and Rahman, Mohd Vahaj ur},
  journal={arXiv preprint arXiv:2602.22405},
  year={2026},
  url={https://arxiv.org/abs/2602.22405}
}
```

## License

MIT License - see [LICENSE](LICENSE) for details.

## Acknowledgments

- AWS for compute resources
- RDKit for cheminformatics
- PyTorch and PyTorch Geometric for deep learning
- DeepChem for MoleculeNet benchmark data

## Contact

- **Author**: Syed Omer Shah
- **Email**: syedomer@buffalo.edu
- **GitHub**: [@Syedomershah99](https://github.com/Syedomershah99)
- **Hugging Face**: [OmerShah](https://huggingface.co/OmerShah)
- **ORCID**: [0009-0006-2463-2610](https://orcid.org/0009-0006-2463-2610)
- **Affiliation**: University at Buffalo
