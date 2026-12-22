import os
from transformers import AutoTokenizer
from datasets import load_from_disk
from textSummarizer.entity import DataTransformationConfig


class DataTransformation:
    def __init__(self, config: DataTransformationConfig):
        self.config = config
        self.tokenizer = AutoTokenizer.from_pretrained(config.tokenizer_name)

    def convert_examples_to_features(self, batch):
        # Tokenizes both sides; summaries end up in the "labels" column.
        return self.tokenizer(
            batch["dialogue"],
            max_length=self.config.max_input_length,
            truncation=True,
        ) | {
            "labels": self.tokenizer(
                text_target=batch["summary"],
                max_length=self.config.max_target_length,
                truncation=True,
            )["input_ids"]
        }

    def convert(self):
        dataset = load_from_disk(self.config.data_path)
        dataset = dataset.map(self.convert_examples_to_features, batched=True)
        dataset.save_to_disk(os.path.join(self.config.root_dir, "samsum_dataset"))
