from dataclasses import dataclass


@dataclass(frozen=True)
class DataIngestionConfig:
    root_dir: str
    source_URL: str
    local_data_file: str
    unzip_dir: str


@dataclass(frozen=True)
class DataValidationConfig:
    root_dir: str
    data_path: str
    STATUS_FILE: str
    ALL_REQUIRED_FILES: list


@dataclass(frozen=True)
class DataTransformationConfig:
    root_dir: str
    data_path: str
    tokenizer_name: str
    max_input_length: int
    max_target_length: int


@dataclass(frozen=True)
class ModelTrainerConfig:
    root_dir: str
    data_path: str
    model_ckpt: str
    adapter_path: str
    lora: dict           # passed to peft.LoraConfig
    training_args: dict  # passed to transformers.TrainingArguments


@dataclass(frozen=True)
class ModelEvaluationConfig:
    root_dir: str
    data_path: str
    model_ckpt: str
    adapter_path: str
    metric_file_name: str
    max_input_length: int
    generation: dict     # passed to model.generate
