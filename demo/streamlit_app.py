"""
Streamlit demo: summarize a chat with Pegasus + the LoRA adapter in models/.

    pip install -r demo/requirements.txt
    streamlit run demo/streamlit_app.py

Runs on CPU in bfloat16, which needs about 1.8 GB of RAM, so it fits on Streamlit Community
Cloud. Summaries match the fp32 model on the examples below.
"""
import time
from pathlib import Path

import streamlit as st
import torch
import yaml

ROOT = Path(__file__).resolve().parent.parent
ADAPTER = ROOT / "models" / "pegasus-samsum-lora"
BASE = "google/pegasus-cnn_dailymail"
# The safetensors conversion of the base model (its refs/pr/12). Unlike the .bin file on main,
# it can be read one tensor at a time, which keeps peak memory under the hosting limit.
BASE_REVISION = "7db4e727842ad86cc5cdfeaef4d14c6fb2b46511"
GENERATION = yaml.safe_load((ROOT / "params.yaml").read_text())["Generation"]
MAX_INPUT_TOKENS = 512

EXAMPLES = {
    "Weekend plans": (
        "Priya: Are we still on for hiking on Saturday?\n"
        "Rohan: Yes! But the forecast says rain in the morning.\n"
        "Priya: Ugh. Shall we start at noon instead?\n"
        "Rohan: Works for me. I'll pick you up at 11:30.\n"
        "Priya: Perfect, I'll pack sandwiches."
    ),
    "Lost keys": (
        "Sam: Have you seen my car keys?\n"
        "Leah: Did you check your jacket?\n"
        "Sam: Yes, twice. Not there.\n"
        "Leah: You had them when you came back from the gym.\n"
        "Sam: Found them! They were in my gym bag.\n"
        "Leah: Classic."
    ),
    "Team deadline": (
        "Maya: The client wants the report by Thursday, not Friday.\n"
        "Arjun: That's tight. I still need the sales numbers from finance.\n"
        "Maya: I'll ask Neha to send them today.\n"
        "Arjun: Thanks. If I get them by tonight I can finish the charts tomorrow.\n"
        "Maya: Great, then I'll review it Wednesday evening."
    ),
}


@st.cache_resource(show_spinner=False)
def load_model():
    """Build the model empty in bfloat16, then stream the base weights in one tensor at a
    time. transformers 4.44 would otherwise hold a full fp32 copy (2.3 GB) during loading."""
    from huggingface_hub import hf_hub_download
    from peft import PeftModel
    from safetensors import safe_open
    from transformers import AutoConfig, AutoModelForSeq2SeqLM, AutoTokenizer
    from transformers.modeling_utils import no_init_weights

    config = AutoConfig.from_pretrained(BASE, revision=BASE_REVISION)
    torch.set_default_dtype(torch.bfloat16)
    try:
        with no_init_weights():  # every weight is overwritten below; positions are computed
            model = AutoModelForSeq2SeqLM.from_config(config)
    finally:
        torch.set_default_dtype(torch.float32)

    state = model.state_dict()
    path = hf_hub_download(BASE, "model.safetensors", revision=BASE_REVISION)
    with torch.no_grad(), safe_open(path, framework="pt") as weights:
        for name in weights.keys():
            if name in state:
                state[name].copy_(weights.get_tensor(name))
    model.tie_weights()

    model = PeftModel.from_pretrained(model, str(ADAPTER)).merge_and_unload().eval()
    tokenizer = AutoTokenizer.from_pretrained(BASE, revision=BASE_REVISION)
    return tokenizer, model


@torch.inference_mode()
def summarize(text):
    tokenizer, model = load_model()
    inputs = tokenizer(text, max_length=MAX_INPUT_TOKENS, truncation=True, return_tensors="pt")
    output = model.generate(**inputs, **GENERATION)
    summary = tokenizer.decode(output[0], skip_special_tokens=True)
    return summary.replace("<n>", " ").strip(), inputs["input_ids"].shape[1]


st.set_page_config(page_title="Chat summarizer · Pegasus + LoRA", page_icon="💬", layout="centered")
st.title("Chat summarizer")
st.write(
    "Pegasus fine-tuned with LoRA on the SAMSum chat dataset, trained on a 4 GB laptop GPU. "
    "Paste a conversation, one message per line as `Name: message`."
)

choice = st.selectbox("Start from an example", list(EXAMPLES), index=0)
text = st.text_area("Conversation", EXAMPLES[choice], height=220)

if st.button("Summarize", type="primary", disabled=not text.strip()):
    with st.spinner("Loading the model (first run only, about a minute)..."):
        load_model()
    with st.spinner("Summarizing..."):
        start = time.perf_counter()
        summary, n_tokens = summarize(text)
        seconds = time.perf_counter() - start
    st.subheader("Summary")
    st.success(summary or "(empty summary)")
    note = f"{seconds:.1f} s on CPU · {n_tokens} input tokens"
    if n_tokens >= MAX_INPUT_TOKENS:
        note += f" · input was cut to the first {MAX_INPUT_TOKENS} tokens"
    st.caption(note)

with st.sidebar:
    st.header("How good is it?")
    st.markdown(
        "ROUGE F1 on all 819 SAMSum test chats:\n\n"
        "| | R-1 | R-2 | R-L |\n|---|---|---|---|\n"
        "| Base Pegasus | 0.319 | 0.098 | 0.245 |\n"
        "| **+ LoRA** | **0.513** | **0.265** | **0.422** |"
    )
    st.markdown(
        "**Limits:** trained on short English chats. It can mix up who said or did what, "
        "and only the first 512 tokens are read."
    )
    st.markdown("[Source code and training details](https://github.com/ItisAarya/Text-Summarization-NLP-Project)")
