from typing import Literal

from pydantic import BaseModel, Field

ModelChoice = Literal["bertweet", "roberta", "distilbert", "all"]


class PredictRequest(BaseModel):
    text: str = Field(..., min_length=1, max_length=1000, description="Text to analyse")
    model: ModelChoice = Field(
        default="bertweet",
        description="Which fine-tuned model to use, or 'all' to compare all three",
    )


class SinglePrediction(BaseModel):
    model: str
    label: str
    confidence: float
    probabilities: dict[str, float]


class ComparePredictResponse(BaseModel):
    """Returned when model='all' is requested."""
    results: list[SinglePrediction]


# The /predict endpoint returns either a SinglePrediction or a ComparePredictResponse
# depending on the 'model' field in the request — see app/main.py.
PredictResponse = SinglePrediction | ComparePredictResponse
