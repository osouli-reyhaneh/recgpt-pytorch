# RecGPT: Generative Pre-training for Text-based Recommendation

PyTorch implementation of a small generative recommendation experiment inspired by RecGPT.

Important: This repository is a lightweight educational reproduction, not the original RecGPT-7B implementation. The paper uses domain-adapted, fully trained 7B models; this project uses distilgpt2 with LoRA on a small MovieLens sample.

## Paper

- Title: RecGPT: Generative Pre-training for Text-based Recommendation
- Authors: Hoang Ngo and Dat Quoc Nguyen
- Venue: ACL 2024, Short Papers, pages 302-313
- Paper: https://aclanthology.org/2024.acl-short.29/
- DOI: https://doi.org/10.18653/v1/2024.acl-short.29
- Original resources: https://github.com/VinAIResearch/RecGPT

## Project overview

This experiment formats MovieLens user histories as text prompts and fine-tunes a causal language model to generate the next movie title.

### Implementation

- Backbone: distilgpt2
- Fine-tuning: LoRA via PEFT
- LoRA rank: 8
- LoRA alpha: 16
- Target module: c_attn
- Dataset: MovieLens 100K
- Sample limit: 400 examples
- Training: 3 epochs, CPU

The trainable LoRA parameters were 147,456, or 0.1797% of the model's 82,060,032 parameters.

## Results

| Epoch | Average training loss |
|:---:|---:|
| 1 | 2.2983 |
| 2 | 1.9633 |
| 3 | 1.8452 |

The script's exact-title generative match on the 20-example evaluation subset was 0/20 (0.0000). The loss decreased during training, but this evaluation result shows that the experiment did not achieve successful exact-title generation. These results are from a small educational run and should not be interpreted as reproducing the paper's reported results.

## Project structure

recgpt_project/
|-- data/                  # MovieLens files; not committed
|-- src/
|   |-- dataset.py
|   |-- evaluate.py
|   |-- model.py
|   +-- train.py
|-- requirements.txt
+-- .gitignore

## Setup

### Windows PowerShell

git clone https://github.com/osouli-reyhaneh/recgpt-pytorch.git
cd recgpt-pytorch
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt

If PowerShell blocks activation, run this for the current terminal session, then activate the environment:

Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process -Force
.\venv\Scripts\Activate.ps1

### Dataset

Place the MovieLens 100K files u.data and u.item in the data/ directory. The training script expects:

data/u.data
data/u.item

### Train and evaluate

From the repository root:

python src\train.py

The LoRA adapter and tokenizer are saved to:

checkpoints/recgpt_lora/

## Requirements

See requirements.txt for the Python dependencies.

## Citation

@inproceedings{ngo-nguyen-2024-recgpt,
  title = "{R}ec{GPT}: Generative Pre-training for Text-based Recommendation",
  author = "Ngo, Hoang and Nguyen, Dat Quoc",
  booktitle = "Proceedings of the 62nd Annual Meeting of the Association for Computational Linguistics (Volume 2: Short Papers)",
  month = aug,
  year = "2024",
  address = "Bangkok, Thailand",
  publisher = "Association for Computational Linguistics",
  pages = "302--313",
  doi = "10.18653/v1/2024.acl-short.29",
  url = "https://aclanthology.org/2024.acl-short.29/"
}

## Author

Reyhaneh Osouli
PhD Student in Software Engineering
GitHub: https://github.com/osouli-reyhaneh
