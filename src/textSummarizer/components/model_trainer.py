import numpy as np
import torch
from datasets import load_from_disk
from peft import LoraConfig, get_peft_model
from transformers import (AutoModelForSeq2SeqLM, AutoTokenizer, DataCollatorForSeq2Seq,
                          Trainer, TrainingArguments)
from textSummarizer.entity import ModelTrainerConfig

# torch >= 2.6 refuses to load the NumPy random state saved in our own checkpoints
# unless these types are allowed, which would break --resume.
torch.serialization.add_safe_globals(
    [np._core.multiarray._reconstruct, np.ndarray, np.dtype, type(np.dtype(np.uint32))])


class ModelTrainer:
    def __init__(self, config: ModelTrainerConfig):
        self.config = config

    def train(self, resume=False):
        """Fine-tune Pegasus with LoRA: the base model stays frozen and only small
        adapter layers (~1.4% of the weights) are trained, which fits in 4 GB."""
        tokenizer = AutoTokenizer.from_pretrained(self.config.model_ckpt)
        model = AutoModelForSeq2SeqLM.from_pretrained(self.config.model_ckpt)
        model.config.use_cache = False  # not compatible with gradient checkpointing
        model.enable_input_require_grads()  # lets gradients reach LoRA through frozen embeddings
        model = get_peft_model(model, LoraConfig(task_type="SEQ_2_SEQ_LM", **self.config.lora))
        model.print_trainable_parameters()

        dataset = load_from_disk(self.config.data_path)
        dataset = dataset.select_columns(["input_ids", "attention_mask", "labels"])

        trainer = Trainer(
            model=model,
            args=TrainingArguments(
                output_dir=self.config.root_dir,
                report_to="none",
                label_names=["labels"],
                gradient_checkpointing_kwargs={"use_reentrant": False},
                **self.config.training_args,
            ),
            data_collator=DataCollatorForSeq2Seq(tokenizer, model=model),
            train_dataset=dataset["train"],
            eval_dataset=dataset["validation"],
        )
        trainer.train(resume_from_checkpoint=resume)

        model.save_pretrained(self.config.adapter_path)
