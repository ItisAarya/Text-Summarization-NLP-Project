# Chat summarization with Pegasus + LoRA, trained on a 4 GB laptop GPU

[![Live demo](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://pegasus-chat-summarizer.streamlit.app)
[![tests](https://github.com/ItisAarya/Text-Summarization-NLP-Project/actions/workflows/tests.yaml/badge.svg)](https://github.com/ItisAarya/Text-Summarization-NLP-Project/actions/workflows/tests.yaml)
![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

Summarizes a chat conversation in one or two sentences. Google's
[Pegasus](https://huggingface.co/google/pegasus-cnn_dailymail) (570M parameters) is fine-tuned
on the SAMSum dialogue dataset with LoRA, on a GTX 1650 laptop GPU with 4 GB of memory.

**[Try it in the browser](https://pegasus-chat-summarizer.streamlit.app)**: paste a chat, get a summary in a few seconds on CPU.

## Main findings

- **Fine-tuning 1.4% of the weights lifts ROUGE-1 from 0.319 to 0.513** (+61%) on all 819
  SAMSum test dialogues. ROUGE-2 goes from 0.098 to 0.265.
- **It fits on a 4 GB GPU** with LoRA, gradient checkpointing and length-grouped batches:
  3 epochs take 2.6 hours, and the adapter is a 33 MB file.
- **fp16 was the wrong choice on this card**: slower than fp32, and it made some summaries
  come out empty. Everything here runs in fp32; the CPU demo runs in bf16 with identical
  summaries on the examples tested.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/img/rouge_dark.png">
  <img alt="Bar chart: ROUGE-1, ROUGE-2 and ROUGE-L for base Pegasus (0.319, 0.098, 0.245) and the LoRA fine-tuned model (0.513, 0.265, 0.422)" src="docs/img/rouge_light.png">
</picture>

## Example

```text
Priya: Are we still on for hiking on Saturday?
Rohan: Yes! But the forecast says rain in the morning.
Priya: Ugh. Shall we start at noon instead?
Rohan: Works for me. I'll pick you up at 11:30.
Priya: Perfect, I'll pack sandwiches.
```

**Summary:** Priya and Rohan are going hiking on Saturday, but the forecast says rain in the
morning. Rohan will pick Priya up at 11:30. Priya will pack sandwiches.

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

The chart above is drawn by `python docs/make_figure.py`.

## Run the demo locally

```bash
pip install -r demo/requirements.txt
streamlit run demo/streamlit_app.py
```

The demo runs on CPU in bfloat16 and uses about 1.6 GB of RAM. It streams the base weights in
one tensor at a time instead of loading the whole fp32 checkpoint, which keeps it under the
2.7 GB limit of Streamlit Community Cloud and cuts loading from about 100 s to 5 s.

## Limitations

The model is trained on short English chats. It can mix up who said or did what, and input
longer than 512 tokens is cut off.

## Credits

Based on the [end-to-end text summarization project](https://github.com/krishnaik06/Text-Summarization-NLP-Project)
by Krish Naik and Bappy Ahmed (MIT License). The SAMSum dataset is licensed for
non-commercial use (CC BY-NC-ND 4.0).
