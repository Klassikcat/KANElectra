---
library_name: pytorch
pipeline_tag: token-classification
language:
  - en
datasets:
  - Salesforce/wikitext
tags:
  - electra
  - kolmogorov-arnold-networks
  - b-spline
  - replaced-token-detection
metrics:
  - accuracy
  - f1
  - precision
  - recall
---

# KANElectra — ELECTRA with Low-Rank B-Spline Kolmogorov–Arnold Networks

[![Hugging Face](https://img.shields.io/badge/%F0%9F%A4%97%20Hugging%20Face-klassikcat%2FKANElectra-yellow)](https://huggingface.co/klassikcat/KANElectra)
[![GitHub](https://img.shields.io/badge/GitHub-Klassikcat%2FKANElectra-black)](https://github.com/Klassikcat/KANElectra)

## Introduction

Kolmogorov–Arnold Networks (KANs) replace fixed linear weights with learnable univariate B-spline activation functions on edges, offering both expressive nonlinearity and direct interpretability.

While KANs have been explored in vision and decoder architectures, this repository applies B-spline KANs to an **ELECTRA Transformer Encoder** (**KANElectra**) — combining full-rank linear capacity with interpretable Low-Rank B-spline KAN attention projections and a full B-spline classifier head.

## Pretrained Model (Hugging Face)

The pretrained **KANElectra Discriminator** (`94.44M` params, `0.90M` B-spline params) is available on Hugging Face:

- **Model Hub**: [https://huggingface.co/klassikcat/KANElectra](https://huggingface.co/klassikcat/KANElectra)

### Quick Load

```shell
pip install git+https://github.com/Klassikcat/KANElectra.git huggingface_hub safetensors transformers
```

```python
import json
import torch
from huggingface_hub import hf_hub_download
from safetensors.torch import load_file
from transformers import AutoTokenizer
from ElectraKAN.modules import ElectraDiscriminator

repo_id = "klassikcat/KANElectra"
cfg = json.load(open(hf_hub_download(repo_id, "config.json")))
tokenizer = AutoTokenizer.from_pretrained(repo_id)

disc = ElectraDiscriminator(**cfg)
disc.load_state_dict(load_file(hf_hub_download(repo_id, "model.safetensors")))
disc.eval()

enc = tokenizer("The quick brown fox jumps over the lazy dog.", return_tensors="pt")
with torch.no_grad():
    logits = disc(enc["input_ids"], enc["attention_mask"], enc["token_type_ids"])
    prob_replaced = torch.softmax(logits, dim=-1)[0, :, 1]
```

## Architecture

![KAN Electra Model](static/electra.png)

- **Generator (discarded after pretraining)**: Lightweight 12-layer standard Transformer (`hidden_dim=256`, `num_heads=4`, `ff_dim=1024`, `nn.Linear`, `25.27M` params) trained with Masked Language Modeling (15% dynamic masking).
- **Discriminator (kept for downstream & interpretability)**: 12-layer Transformer (`hidden_dim=768`, `num_heads=12`, `ff_dim=2048`, `94.44M` params):
  - **Attention (`LowRankKANLinear`)**: Fused QKV and output projections use a LoRA-style residual B-spline bottleneck:
    $$y = Wx + b + U \cdot \mathrm{KAN}(\mathrm{LayerNorm}(Vx))$$
    with `rank=64`, `grid_size=5`, `spline_order=3`, `grid_range=[-3, 3]`, and zero-initialized $U$ so training starts smoothly from a standard linear projection.
  - **Classifier Head (`KANLinear`)**: Full B-spline KAN (`768 -> 2`) acting as a Generalized Additive Model ($z_c(h) = \sum_i \phi_{c,i}(h_i)$), allowing exact per-token attribution without approximations.
  - **Initialization & Normalization**: Standard BERT/ELECTRA $\mathcal{N}(0, 0.02)$ initialization, `InputEmbedding` LayerNorm, and FlashAttention-compatible `F.scaled_dot_product_attention`.

### Pretraining Setup & Results

| Setting | Value |
| --- | --- |
| **Dataset** | `Salesforce/wikitext` (`wikitext-103-raw-v1`), packed into 512-token `[CLS] ... [SEP]` chunks (0% PAD waste) |
| **Tokenizer** | `google/electra-base-discriminator` (`vocab_size=30,522`) |
| **Precision & Hardware** | `bf16-mixed`, NVIDIA A100-SXM4-40GB (`batch_size=128`, `gradient_checkpointing=True`) |
| **Optimizer & Schedule** | `AdamW` (`weight_decay=0.01`, `grad_clip=1.0`), Linear Warmup + Cosine Decay (`gen_lr=3e-4`, `disc_lr=2e-4`) |
| **KAN Regularization** | `kan_reg_weight=1e-5` (L1 + entropy sparsity on B-spline weights) |
| **Epochs** | 5 epochs |

**Validation Metrics (Epoch 4 Best Checkpoint)**:

| Metric | Value |
| --- | ---: |
| `val_discriminator_loss` | `0.2211` |
| `val_accuracy` | `91.40%` |
| `val_f1` (binary, replaced token) | `0.6604` |
| `val_precision` | `78.23%` |
| `val_recall` | `57.14%` |
| `val_generator_loss` | `6.731` |

![Training Curves](static/training_curves.png)

#### Reading the Training Curves

The curves illustrate the classic ELECTRA adversarial curriculum across five stages:
1. **Rare-token shortcut (`step 0–300`)**: While the generator is still near-random (`gen_loss: 10.3 → 8.8`), the discriminator quickly catches rare/unnatural replacements (`F1 → ~0.25`).
2. **Unigram reset (`step 300–1,000`)**: Once the generator learns corpus unigram frequencies (`gen_loss ~7.2`), the rare-token shortcut breaks and discriminator `F1` resets to `0.0`.
3. **Discriminator context emergence (`step 1,000–3,000`)**: The discriminator begins using context (`val_loss: 0.415 → 0.356`, `val_f1: 0.0 → 0.25`).
4. **Adversarial transition (`step 3,000–4,000`)**: The generator breaks past the `7.2` unigram plateau (`7.2 → 6.9`) and produces more plausible replacements, causing a brief dip in discriminator `F1` (`0.25 → 0.21`) and a small uptick in `val_loss` (`0.356 → 0.367`).
5. **Joint convergence (`step 4,000–8,500`)**: Against the stronger generator, the discriminator learns richer contextual features and converges cleanly to `val_loss ≈ 0.215` and `val_f1 ≈ 0.67`.

## Explainability (`ElectraKAN.interpret`)

Because the discriminator classifier head is a full B-spline `KANLinear` and every attention projection contains a `LowRankKANLinear`, you can inspect the learned model directly:

```python
from ElectraKAN.interpret import (
    kan_layers,
    top_edges,
    plot_edges,
    explain_token,
    max_activating_contexts,
    kan_nonlinearity_ratio,
)

# 1) Plot top learned B-spline edge curves in the classifier head
head = dict(kan_layers(disc))["classifier"]
plot_edges(head, top_edges(head, k=12), cols=4)

# 2) Exact per-dimension attribution for a single token's decision
#    sum_i (phi_{1,i}(h_i) - phi_{0,i}(h_i)) == logit(replaced) - logit(original)
attrs = explain_token(head, hidden_vec, top_k=8)

# 3) Link top hidden dimensions to human-readable max-activating contexts
ctx = max_activating_contexts(disc, val_loader, tokenizer, dims=[d for d, _, _ in attrs[:3]])

# 4) Measure ||U * KAN(LN(Vx))|| / ||Wx + b|| across all 12 encoder layers
ratios = kan_nonlinearity_ratio(disc, input_ids, attention_mask, token_type_ids)
```

![Discriminator Classifier Head B-splines](static/classifier_bsplines.png)

![Last Layer Attention QKV Bottleneck B-splines](static/qkv_bsplines.png)

#### Observations on the Learned B-Spline Curves

- **Smooth `SiLU`-dominated edges under sparsity regularization**: Most top-ranked edges follow smooth, monotonic `±c · SiLU(x)` curves. In `KANLinear`, the sparsity penalty (`kan_reg_weight=1e-5`) applies to `spline_weight` while leaving `base_weight * SiLU(x)` unpenalized, so the optimizer suppresses spline oscillations (`kan_reg: 125 → 66`) whenever the 12-layer encoder representations are already separable with smooth monotonic boundaries.
- **From curves to linguistic meaning**: Individual hidden dimensions (e.g., `hidden[461]`) are abstract in isolation. Pairing `explain_token()` (exact per-dimension logit attribution) with `max_activating_contexts()` links each active B-spline edge to concrete token contexts; setting `kan_reg_weight=0.0` (or disabling the `SiLU` base branch) can be used in ablations to study purely spline-driven nonlinearity.

## Installation

```shell
# Install from source (Python >= 3.10, PyTorch >= 2.2)
pip install -e .

# Or with uv
uv sync
```

## Training

### Google Colab (Recommended — GPU / TPU Auto-Config)

Open [notebooks/train_colab_a100.ipynb](notebooks/train_colab_a100.ipynb) to pretrain on Colab GPU (A100 / L4 / T4) or TPU, plot training curves & learned B-spline edge curves, run explainability analysis, and export to Hugging Face Hub.

### Local CLI (Hydra)

```shell
python scripts/pretraining/train.py
```

### Helm Charts

```shell
# Run training with default configuration
helm install electra-training ./helm/electra-training

# Run training with specific image tag
helm install electra-training ./helm/electra-training --set image.tag=v1.0.0

# Run training with custom configuration
helm install electra-training ./helm/electra-training -f custom-values.yaml

# Uninstall training job
helm uninstall electra-training
```

The Helm chart uses the following resources:
- CPU: 8 vCPU
- GPU: 4 GPUs
- Memory: 8Gi (request) / 16Gi (limit)
- Node: Scheduled on nodes with label `env=batch`

### Docker

```shell
git clone https://github.com/Klassikcat/KANElectra
docker buildx build -t kanelectra:latest -f Dockerfile .
docker run <image-name>
```

## TensorRT Convert

```shell
trtexec \
    --onnx=${your_onnx_engine_path} \
    --saveEngine=${engine_save_path} \
    --minShape=1x512,1x512,1x512 \
    --optShape=${opt_batch_size}x512,${opt_batch_size}x512,${opt_batch_size}x512 \
    --maxShape=${max_batch_size}x512,${max_batch_size}x512,${max_batch_size}x512
```
