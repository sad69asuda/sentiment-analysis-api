-- Monitoring queries for the Sentiment Analysis API's predictions table.
-- Run these against the sentiment_api database (psql, DBeaver, pgAdmin, etc).

-- 1. Daily prediction volume — basic usage tracking
SELECT
    DATE(created_at) AS day,
    COUNT(*) AS prediction_count
FROM predictions
GROUP BY DATE(created_at)
ORDER BY day DESC;


-- 2. Average confidence over time, per model — a simple drift proxy.
--    A sustained downward trend can indicate the incoming text distribution
--    has shifted away from what the model was trained on (e.g. different
--    domain, different language mix, adversarial input).
SELECT
    model,
    DATE(created_at) AS day,
    ROUND(AVG(confidence)::numeric, 4) AS avg_confidence,
    COUNT(*) AS n_predictions
FROM predictions
GROUP BY model, DATE(created_at)
ORDER BY model, day DESC;


-- 3. Label distribution per model — flags class-balance shifts.
--    If "neutral" suddenly dominates for a model that's usually balanced,
--    that's worth investigating (could be a genuine shift in input text,
--    or a regression like the tokenizer bug this project hit in Phase 1).
SELECT
    model,
    label,
    COUNT(*) AS n,
    ROUND(100.0 * COUNT(*) / SUM(COUNT(*)) OVER (PARTITION BY model), 1) AS pct_of_model_total
FROM predictions
GROUP BY model, label
ORDER BY model, label;


-- 4. Low-confidence predictions — candidates for manual review.
--    Anything below 0.6 confidence is a case where the model itself is
--    signalling genuine uncertainty, similar to the "mixed sentiment"
--    example documented in the README.
SELECT
    id, text, model, label, confidence, created_at
FROM predictions
WHERE confidence < 0.6
ORDER BY created_at DESC
LIMIT 50;


-- 5. Model agreement rate for the same input text, when queried via model="all".
--    Requires grouping by (text, created_at) since multiple rows are logged
--    per "all" request, one per model, in the same background-task batch.
WITH grouped AS (
    SELECT
        text,
        created_at,
        COUNT(DISTINCT label) AS distinct_labels,
        COUNT(*) AS n_models
    FROM predictions
    GROUP BY text, created_at
    HAVING COUNT(*) > 1  -- only rows logged together via model="all"
)
SELECT
    CASE WHEN distinct_labels = 1 THEN 'unanimous' ELSE 'disagreement' END AS outcome,
    COUNT(*) AS n_requests
FROM grouped
GROUP BY outcome;
