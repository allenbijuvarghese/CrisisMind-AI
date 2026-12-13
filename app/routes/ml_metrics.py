import os
import json
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel
BENCHMARK_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "ml", "models_benchmark.json"))
from app.agents.classification_agent import ClassificationAgent
from app.agents.verification_agent import VerificationAgent
from app.agents.severity_agent import SeverityAgent

router = APIRouter(prefix="/api/ml", tags=["Machine Learning"])

cls_agent = ClassificationAgent()
ver_agent = VerificationAgent()
sev_agent = SeverityAgent()

class PredictRequest(BaseModel):
    text: str

@router.get("/metrics", summary="Get ML model benchmarks, architectures and evaluation metrics")
def get_ml_metrics():
    """Returns evaluation metrics, confusion matrices, and dataset metadata for all 3 ML models."""
    if not os.path.exists(BENCHMARK_PATH):
        raise HTTPException(status_code=404, detail="Benchmark metrics not found. Please train models first.")
    
    with open(BENCHMARK_PATH, "r", encoding="utf-8") as f:
        data = json.load(f)
    return data

@router.post("/predict", summary="Live real-time inference across all 3 production ML models")
def live_predict(req: PredictRequest):
    """Executes live inference through all 3 production models for interactive evaluation."""
    context = {"description": req.text, "disaster_type": "Unspecified", "latitude": 10.115, "longitude": 76.355}
    
    cls_out = cls_agent.run(context)
    context["predicted_disaster_type"] = cls_out["output"]["predicted_disaster_type"]
    
    ver_out = ver_agent.run(context)
    sev_out = sev_agent.run(context)

    return {
        "text": req.text,
        "classification": cls_out["output"],
        "verification": ver_out["output"],
        "severity": sev_out["output"]
    }

@router.post("/retrain", summary="Trigger retraining of all 3 production ML models")
def trigger_retrain():
    try:
        from app.ml.train_all_models import run_all_training
        run_all_training()
        with open(BENCHMARK_PATH, "r", encoding="utf-8") as f:
            data = json.load(f)
        return {
            "status": "success",
            "message": "All 3 machine learning models retrained and deployed successfully.",
            "metrics": data
        }
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Retraining failed: {str(e)}")
