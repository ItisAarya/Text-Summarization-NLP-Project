from functools import lru_cache

import uvicorn
from fastapi import FastAPI
from fastapi.responses import RedirectResponse
from pydantic import BaseModel, Field

from textSummarizer.pipeline.prediction import PredictionPipeline

app = FastAPI(title="Text Summarizer")


class SummaryRequest(BaseModel):
    text: str = Field(..., min_length=1, example="Amanda: I baked cookies. Do you want some?\nJerry: Sure!")


@lru_cache(maxsize=1)
def get_pipeline():
    """Load the model on the first request and keep it in memory."""
    return PredictionPipeline()


@app.get("/", include_in_schema=False)
def index():
    return RedirectResponse(url="/docs")


@app.post("/predict")
def predict(request: SummaryRequest):
    return {"summary": get_pipeline().predict(request.text)}


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8080)
