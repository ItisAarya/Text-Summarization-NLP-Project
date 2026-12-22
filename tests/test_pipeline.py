"""Fast checks that need neither a GPU nor a model download."""
import pytest

from textSummarizer.components.data_validation import DataValidation
from textSummarizer.config.configuration import ConfigurationManager
from textSummarizer.entity import DataValidationConfig


def make_validator(tmp_path, splits):
    data = tmp_path / "data"
    data.mkdir()
    for split in splits:
        (data / split).mkdir()
    return DataValidation(DataValidationConfig(
        root_dir=str(tmp_path), data_path=str(data), STATUS_FILE=str(tmp_path / "status.txt"),
        ALL_REQUIRED_FILES=["train", "test", "validation"]))


def test_validation_accepts_extra_files(tmp_path):
    validator = make_validator(tmp_path, ["train", "test", "validation", "zz_extra"])
    assert validator.validate_all_files_exist() is True


def test_validation_fails_when_a_split_is_missing(tmp_path):
    validator = make_validator(tmp_path, ["train", "validation"])
    with pytest.raises(FileNotFoundError, match="test"):
        validator.validate_all_files_exist()
    assert (tmp_path / "status.txt").read_text() == "Validation status: False"


def test_all_configs_load():
    manager = ConfigurationManager()
    manager.get_data_ingestion_config()
    manager.get_data_validation_config()
    manager.get_data_transformation_config()
    trainer = manager.get_model_trainer_config()
    evaluation = manager.get_model_evaluation_config()
    assert trainer.adapter_path == evaluation.adapter_path
    assert trainer.model_ckpt == evaluation.model_ckpt


def test_rouge_of_identical_text_is_one():
    pytest.importorskip("torch")
    from textSummarizer.components.model_evaluation import compute_rouge
    scores = compute_rouge(["Amanda baked cookies."], ["Amanda baked cookies."])
    assert all(value == pytest.approx(1.0) for value in scores.values())
