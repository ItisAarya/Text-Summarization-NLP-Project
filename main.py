"""Run the full pipeline, or only some stages:

    python main.py
    python main.py --stages train evaluate
    python main.py --stages train --resume
"""
import argparse

from textSummarizer.logging import logger
from textSummarizer.pipeline.stage_01_data_ingestion import DataIngestionTrainingPipeline
from textSummarizer.pipeline.stage_02_data_validation import DataValidationTrainingPipeline
from textSummarizer.pipeline.stage_03_data_transformation import DataTransformationTrainingPipeline
from textSummarizer.pipeline.stage_04_model_trainer import ModelTrainerTrainingPipeline
from textSummarizer.pipeline.stage_05_model_evaluation import ModelEvaluationTrainingPipeline

STAGES = {
    "ingest": DataIngestionTrainingPipeline,
    "validate": DataValidationTrainingPipeline,
    "transform": DataTransformationTrainingPipeline,
    "train": ModelTrainerTrainingPipeline,
    "evaluate": ModelEvaluationTrainingPipeline,
}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Pegasus text summarization pipeline")
    parser.add_argument("--stages", nargs="+", choices=STAGES, default=list(STAGES))
    parser.add_argument("--resume", action="store_true", help="continue training from the last checkpoint")
    args = parser.parse_args()

    for name in args.stages:
        logger.info(f">>>>>> stage {name} started <<<<<<")
        try:
            if name == "train":
                STAGES[name]().main(resume=args.resume)
            else:
                STAGES[name]().main()
        except Exception as e:
            logger.exception(e)
            raise
        logger.info(f">>>>>> stage {name} completed <<<<<<")
