# Text Summarization with Pegasus

Summarizes chat conversations in one or two sentences. It fine-tunes Google's
[Pegasus](https://huggingface.co/google/pegasus-cnn_dailymail) on the SAMSum dialogue
dataset, and the whole thing trains on a laptop GTX 1650 with 4 GB of memory.

## Results

ROUGE F1 on the full SAMSum test set (819 dialogues), same generation settings for every model:

| Model | ROUGE-1 | ROUGE-2 | ROUGE-L | Training time on a GTX 1650 |
|---|---|---|---|---|
| Pegasus, not fine-tuned | 0.319 | 0.098 | 0.245 | none |
| **LoRA, 3 epochs (this repo)** | **0.513** | **0.265** | **0.422** | **2.6 hours** |

## How it fits in 4 GB

- **LoRA**: the 570M-parameter base model stays frozen and only small adapter layers
  (1.4% of the weights) are trained. The result is a 33 MB file, included in `models/`.
- **Gradient checkpointing** and a batch size of 4, accumulated to 16.
- **Batches grouped by length**, so little time is wasted on padding.
- **fp32 instead of fp16**: on this card fp16 was slower, and generating in fp16 made some
  summaries come out empty.

## Setup

Python 3.11 is recommended. On Windows:

```bash
python -m venv venv
venv\Scripts\activate
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install -r requirements.txt
```

The base model (about 2.3 GB) is downloaded on first use.

## Usage

Summarize text with the included model:

```bash
python app.py
```

Then open http://localhost:8080/docs and try `POST /predict` with a body like
`{"text": "Amanda: I baked cookies. Do you want some?\nJerry: Sure!"}`.

Train and evaluate it yourself:

```bash
python main.py                              # all stages
python main.py --stages train evaluate      # only some stages
python main.py --stages train --resume      # continue from the last checkpoint
```

Stages: `ingest`, `validate`, `transform`, `train`, `evaluate`. Model and training settings
are in `params.yaml`, paths are in `config/config.yaml`.

Run the tests with `pip install pytest` and `pytest`.

## Limitations

The model is trained on short English chats. It can mix up who said or did what, and input
longer than 512 tokens is cut off.

## Credits

Based on the [end-to-end text summarization project](https://github.com/krishnaik06/Text-Summarization-NLP-Project)
by Krish Naik and Bappy Ahmed (MIT License). The SAMSum dataset is licensed for
non-commercial use (CC BY-NC-ND 4.0).
