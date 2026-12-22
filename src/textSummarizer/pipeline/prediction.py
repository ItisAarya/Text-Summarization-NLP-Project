import torch
from peft import PeftModel
from tqdm import tqdm
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from textSummarizer.config.configuration import ConfigurationManager


class PredictionPipeline:
    """Loads Pegasus + the LoRA adapter once, then summarizes as many texts as needed."""

    def __init__(self, config=None):
        self.config = config or ConfigurationManager().get_model_evaluation_config()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self.tokenizer = AutoTokenizer.from_pretrained(self.config.model_ckpt)
        model = AutoModelForSeq2SeqLM.from_pretrained(self.config.model_ckpt)
        model = PeftModel.from_pretrained(model, self.config.adapter_path).merge_and_unload()
        self.model = model.to(self.device).eval()

    @torch.no_grad()
    def summarize(self, texts, batch_size=4, progress=False):
        # Batch texts of similar length together to avoid wasted padding.
        order = sorted(range(len(texts)), key=lambda i: len(texts[i]))
        summaries = [""] * len(texts)
        for start in tqdm(range(0, len(order), batch_size), disable=not progress):
            ids = order[start:start + batch_size]
            inputs = self.tokenizer([texts[i] for i in ids], max_length=self.config.max_input_length,
                                    truncation=True, padding=True, return_tensors="pt").to(self.device)
            outputs = self.model.generate(**inputs, **self.config.generation)
            decoded = self.tokenizer.batch_decode(outputs, skip_special_tokens=True)
            for i, summary in zip(ids, decoded):
                summaries[i] = summary.replace("<n>", " ").strip()  # Pegasus writes newlines as <n>
        return summaries

    def predict(self, text):
        return self.summarize([text])[0]
