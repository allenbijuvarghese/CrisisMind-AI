import os
import re
from typing import Dict, Any, List
import joblib
import numpy as np

from app.agents.base_agent import BaseAgent

MODEL_SEV_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "ml", "severity_predictor.joblib"))

CASUALTY_PATTERNS = [
    r'(?<!no\s)(?<!zero\s)(?<!0\s)(\d+)\s*(people|persons|victims|casualties|families|children|kids|patients)?\s*(trapped|stranded|drowning|injured|dead|buried)',
    r'(?<!no\s)(?<!zero\s)(?<!0\s)(trapped|stranded|buried)\s*(\d+)?\s*(people|persons|victims|families)?'
]

MORTAL_DANGER_KEYWORDS = [
    "trapped", "urgent rescue", "collapsing", "casualties", "drowning",
    "buried alive", "suffocating", "severe explosion", "life threat", "unconscious",
    "cardiac arrest", "roof collapsed", "massive blaze", "bleeding severely"
]

HIGH_DANGER_KEYWORDS = [
    "rising water", "fire spreading", "injuries", "smoke", "structure damage",
    "electric wire snapped", "gas leak", "elderly", "children", "hospital",
    "intensive care", "ambulance needed", "oxygen", "hypothermia", "broken bones"
]

MODERATE_DANGER_KEYWORDS = [
    "blocked road", "power outage", "waterlogging", "fallen tree", "fallen branches",
    "minor damage", "overflowing", "traffic halted", "cracked wall", "basement flooded"
]

LOW_DANGER_KEYWORDS = [
    "minor water stagnation", "puddle", "water stagnation", "light rain", "light shower",
    "light drizzle", "drizzle", "small branch", "loose pebbles", "routine maintenance",
    "no life threat", "no casualties", "no injuries", "no damage", "non-emergency",
    "traffic moving slowly", "moving slowly", "calm", "safe", "imperceptible",
    "normal rainfall", "minor"
]

def is_negated(text: str, keyword: str) -> bool:
    """Checks if a keyword is preceded by negation words within a local 4-word window."""
    pattern = r'\b(no|not|without|zero|neither|nor|never|free of)\s+(?:\w+\s+){0,3}' + re.escape(keyword)
    return bool(re.search(pattern, text))

class SeverityAgent(BaseAgent):
    """
    Severity Agent:
    Predicts incident severity (Critical, High, Medium, Low) using a supervised
    Machine Learning model (severity_predictor.joblib) reinforced by extracted
    trapped casualty numbers, mortal threat indicators, and contextual negation checks.
    """
    def __init__(self):
        super().__init__(name="Severity Agent", role="Danger & Casualty Severity Evaluator")
        self.sev_model = None
        self._load_model()

    def _load_model(self):
        """Loads serialized severity prediction model artifact."""
        if os.path.exists(MODEL_SEV_PATH):
            try:
                self.sev_model = joblib.load(MODEL_SEV_PATH)
            except Exception as e:
                print(f"[SeverityAgent Warning]: Could not load severity model: {e}")

    def run(self, context: Dict[str, Any]) -> Dict[str, Any]:
        raw_description = context.get("description", "").strip()
        description_lower = raw_description.lower()
        disaster_type = context.get("predicted_disaster_type", "Other")

        risk_factors: List[str] = []

        # 1. Casualty Count Extraction (verifying non-negation)
        trapped_count = 0
        is_casualty_negated = bool(re.search(r'\b(no|zero|0)\s+(casualties|trapped|deaths|fatalities|injured|victims)\b', description_lower))
        if not is_casualty_negated:
            for pattern in CASUALTY_PATTERNS:
                match = re.search(pattern, description_lower)
                if match:
                    groups = match.groups()
                    for g in groups:
                        if g and g.isdigit():
                            trapped_count = max(trapped_count, int(g))
                    if trapped_count == 0:
                        trapped_count = 1

        if trapped_count > 0:
            risk_factors.append(f"Detected {trapped_count} persons trapped or in immediate danger")

        # 2. Check Danger Cues with Negation Disambiguation
        matched_mortal = [k for k in MORTAL_DANGER_KEYWORDS if k in description_lower and not is_negated(description_lower, k)]
        if matched_mortal:
            risk_factors.append(f"Mortal danger cues: {', '.join(matched_mortal)}")

        matched_high = [k for k in HIGH_DANGER_KEYWORDS if k in description_lower and not is_negated(description_lower, k)]
        if matched_high:
            risk_factors.append(f"Escalation factors: {', '.join(matched_high)}")

        matched_mod = [k for k in MODERATE_DANGER_KEYWORDS if k in description_lower and not is_negated(description_lower, k)]
        if matched_mod:
            risk_factors.append(f"Disruption factors: {', '.join(matched_mod)}")

        matched_low = [k for k in LOW_DANGER_KEYWORDS if k in description_lower and not is_negated(description_lower, k)]
        if matched_low and not matched_mortal and not matched_high:
            risk_factors.append(f"Low-risk situational indicators: {', '.join(matched_low[:3])}")

        # 3. Machine Learning Severity Inference
        ml_severity = None
        prob_dict = {}
        model_source = "Rule Heuristics Baseline"

        if self.sev_model and raw_description:
            try:
                ml_severity = str(self.sev_model.predict([raw_description])[0])
                classes = list(self.sev_model.classes_)
                if hasattr(self.sev_model, "predict_proba"):
                    probs = self.sev_model.predict_proba([raw_description])[0]
                    prob_dict = {cls: round(float(p), 4) for cls, p in zip(classes, probs)}
                model_source = "Supervised Machine Learning (Calibrated Linear Classifier)"
            except Exception as e:
                print(f"[SeverityAgent ML Error]: {e}")

        # 4. Synthesize Final Severity Tier & Score
        if trapped_count >= 2 or matched_mortal or (ml_severity == "Critical" and not matched_low):
            final_severity = "Critical"
            base_score = 85.0 + min(trapped_count * 3.0, 15.0)
        elif (ml_severity == "Low" or (matched_low and not matched_mod and not matched_high)) and trapped_count == 0 and not matched_mortal:
            final_severity = "Low"
            base_score = 20.0
        elif matched_mod and not matched_high and trapped_count == 0:
            final_severity = "Medium"
            base_score = 45.0
        elif ml_severity == "High" or matched_high:
            final_severity = "High"
            base_score = 65.0
        elif ml_severity == "Medium":
            final_severity = "Medium"
            base_score = 45.0
        elif ml_severity == "Low":
            final_severity = "Low"
            base_score = 20.0
        else:
            final_severity = ml_severity or "Medium"
            base_score = 40.0

        final_score = min(round(base_score, 1), 100.0)
        casualty_risk = "High" if (trapped_count > 0 or matched_mortal) else ("Moderate" if matched_high else "Low")

        output = {
            "severity": final_severity,
            "severity_score": final_score,
            "severity_model": model_source,
            "class_probabilities": prob_dict,
            "casualty_risk": casualty_risk,
            "estimated_trapped": trapped_count,
            "risk_factors": risk_factors
        }

        reasoning = (
            f"Assigned severity '{final_severity}' (Impact Score: {final_score}/100) using {model_source}. "
            f"Contributing factors: {'; '.join(risk_factors) if risk_factors else 'Routine situational disruption.'}"
        )

        return self.log_step(status="Completed", output=output, reasoning=reasoning)

