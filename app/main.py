from fastapi import BackgroundTasks, FastAPI, HTTPException

from app.db import log_prediction
from app.model import MODEL_CONFIG, predict
from app.schemas import PredictRequest, PredictResponse

app = FastAPI(
    title="Sentiment Analysis API",
    description=(
        "Serves BERTweet, RoBERTa, and DistilBERT models fine-tuned on TweetEval "
        "sentiment data. Choose a single model or 'all' to compare."
    ),
    version="0.3.0",
)


@app.get("/health")
def health():
    return {"status": "ok", "available_models": list(MODEL_CONFIG.keys())}


@app.post("/predict", response_model=PredictResponse)
def predict_sentiment(request: PredictRequest, background_tasks: BackgroundTasks):
    try:
        result = predict(request.text, model=request.model)
    except ValueError as e:
        raise HTTPException(status_code=422, detail=str(e))

    # Logging happens in the background, after the response is sent —
    # a slow or unavailable DB should never add latency to a prediction.
    if "results" in result:
        for r in result["results"]:
            background_tasks.add_task(
                log_prediction, request.text, r["model"], r["label"], r["confidence"], r["probabilities"]
            )
    else:
        background_tasks.add_task(
            log_prediction, request.text, result["model"], result["label"], result["confidence"], result["probabilities"]
        )

    return result
