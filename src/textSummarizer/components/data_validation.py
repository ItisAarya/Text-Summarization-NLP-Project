import os
from textSummarizer.logging import logger
from textSummarizer.entity import DataValidationConfig


class DataValidation:
    def __init__(self, config: DataValidationConfig):
        self.config = config

    def validate_all_files_exist(self) -> bool:
        """Check that every required dataset split is present."""
        missing = [name for name in self.config.ALL_REQUIRED_FILES
                   if not os.path.exists(os.path.join(self.config.data_path, name))]
        status = not missing

        with open(self.config.STATUS_FILE, "w") as f:
            f.write(f"Validation status: {status}")

        if missing:
            raise FileNotFoundError(f"Missing dataset splits in {self.config.data_path}: {missing}")
        logger.info("All dataset splits found")
        return status
