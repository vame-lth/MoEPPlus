# BabyLM 2026 MoEPPlus Reproduction Repository

This package reproduces training for the two MoEP variants used in our BabyLM 2026 work:

- `moep_unmodified`
- `moep_different_experts`

It is deliberately training-only. Evaluation pipelines, experiment aggregation, and multi-run orchestration are not included.

## Contents

```
data/babylm10m/       BabyLM 10M training corpus shards
models/               Included MoEP architectures
results/              Generated training outputs (ignored by Git)
tokenizer_16k/        Pretrained 16k BPE tokenizer
train.py              Single-run training entry point
```

## Requirements

- Python 3.10 or later
- PyTorch-compatible hardware and drivers appropriate for your platform

Install the pinned training dependencies from this directory:

```bash
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Training

Run one experiment per invocation. Each experiment name must be new, preventing accidental overwrite of a completed run.

```bash
python train.py \
  --experiment_name moep_unmodified_seed42 \
  --model_name moep_unmodified \
  --seed 42
```

```bash
python train.py \
  --experiment_name moep_different_experts_seed42 \
  --model_name moep_different_experts \
  --seed 42
```

Use `python train.py --help` to view the architecture flags. Reproduce additional paper runs by invoking the command separately for each documented seed and architecture configuration.

## Outputs

All generated files remain below `results/<experiment_name>/`:

- final model weights, configuration, tokenizer, and model source at the experiment root
- word-count checkpoints under `checkpoints/chck_<N>M/`
- Hugging Face Trainer state under `trainer_state/`
- command-line arguments and fixed training hyperparameters in `run_config.json`

The saved model directories include the selected model implementation. Load them through Transformers with `trust_remote_code=True` when custom-code loading is required.

## Reproducibility Notes

`train.py` seeds Python-compatible model initialization through Transformers before model construction and records all command-line and fixed training settings. Exact bitwise equality can still depend on PyTorch, CUDA, hardware, and deterministic-kernel settings.

The corpus files retain the `*.train.txt` names from the [BabyLM 2026 Strict-Small dataset](https://huggingface.co/datasets/BabyLM-community/BabyLM-2026-Strict-Small). This is the detoxified 10M-token Strict-Small training set. The dataset is released under the MIT License. The Apache-2.0 code license in this repository applies only to this package's code and does not replace the dataset license.

## Dataset Citation

Use of the BabyLM 2026 Strict-Small dataset requires the following citation:

```bibtex
@misc{choshen2026babylmturns4papers,
  title={BabyLM Turns 4: Call for Papers for the 2026 BabyLM Workshop},
  author={Leshem Choshen and Ryan Cotterell and Mustafa Omer Gul and Jaap Jumelet and Tal Linzen and Aaron Mueller and Suchir Salhan and Raj Sanjay Shah and Alex Warstadt and Ethan Gotlieb Wilcox},
  year={2026},
  eprint={2602.20092},
  archivePrefix={arXiv},
  primaryClass={cs.CL},
  url={https://arxiv.org/abs/2602.20092},
}
```

## Attribution and License

The model implementations are modified and unmodified versions of the MoEP model released by Joonas Tapaninaho for reproducibility: https://github.com/Jtapsa/BabyLM-2025/tree/main

The code in this package is released under the Apache License 2.0; see `LICENSE`.
