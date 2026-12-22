import pandas as pd
from datasets import load_from_disk
from rouge_score import rouge_scorer
from textSummarizer.entity import ModelEvaluationConfig
from textSummarizer.logging import logger
from textSummarizer.pipeline.prediction import PredictionPipeline

ROUGE_NAMES = ["rouge1", "rouge2", "rougeL"]


def compute_rouge(predictions, references):
    """Average ROUGE F1 over all examples."""
    scorer = rouge_scorer.RougeScorer(ROUGE_NAMES, use_stemmer=True)
    scores = [scorer.score(ref, pred) for ref, pred in zip(references, predictions)]
    return {name: sum(s[name].fmeasure for s in scores) / len(scores) for name in ROUGE_NAMES}


class ModelEvaluation:
    def __init__(self, config: ModelEvaluationConfig):
        self.config = config

    def evaluate(self):
        """Score the model on the full SAMSum test set."""
        test = load_from_disk(self.config.data_path)["test"]
        predictions = PredictionPipeline(self.config).summarize(list(test["dialogue"]), progress=True)
        scores = compute_rouge(predictions, list(test["summary"]))

        logger.info(f"ROUGE on {len(test)} test dialogues: {scores}")
        pd.DataFrame([scores]).round(4).to_csv(self.config.metric_file_name, index=False)
        return scores
