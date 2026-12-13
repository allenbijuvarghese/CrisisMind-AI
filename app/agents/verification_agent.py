import os
import math
import re
from typing import Dict, Any, List, Optional
import joblib
import numpy as np

from app.agents.base_agent import BaseAgent

MODEL_FAKE_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "ml", "fake_detector.joblib"))
MODEL_DEDUP_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "ml", "dedup_vectorizer.joblib"))

def haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Calculates great-circle distance in kilometers between two GPS coordinates."""
    r = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (math.sin(dlat / 2) ** 2 +
         math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) *
         math.sin(dlon / 2) ** 2)
    c = 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))
    return r * c

class VerificationAgent(BaseAgent):
    """
    Verification & Duplicate Detection Agent:
    Leverages a supervised Machine Learning classifier (fake_detector.joblib) to filter
    fake/spam/hoax incidents and TF-IDF Vector Cosine Similarity combined with
    spatial Haversine proximity for duplicate incident clustering.
    """
    def __init__(self):
        super().__init__(name="Verification Agent", role="Duplicate Filter & Credibility Validator")
        self.fake_model = None
        self.vectorizer = None
        self._load_models()

    def _load_models(self):
        """Loads serialized fake detector and vectorizer if available."""
        if os.path.exists(MODEL_FAKE_PATH):
            try:
                self.fake_model = joblib.load(MODEL_FAKE_PATH)
            except Exception as e:
                print(f"[VerificationAgent Warning]: Could not load fake model: {e}")
        if os.path.exists(MODEL_DEDUP_PATH):
            try:
                self.vectorizer = joblib.load(MODEL_DEDUP_PATH)
            except Exception as e:
                print(f"[VerificationAgent Warning]: Could not load dedup vectorizer: {e}")

    def compute_cosine_similarity(self, text1: str, text2: str) -> float:
        """Calculates TF-IDF vector cosine similarity between two texts."""
        if not text1 or not text2:
            return 0.0
        if self.vectorizer:
            try:
                vecs = self.vectorizer.transform([text1, text2])
                dot = (vecs[0] @ vecs[1].T).toarray()[0][0]
                norm1 = np.linalg.norm(vecs[0].toarray())
                norm2 = np.linalg.norm(vecs[1].toarray())
                if norm1 > 0 and norm2 > 0:
                    return float(dot / (norm1 * norm2))
            except Exception:
                pass
        # Fallback to Jaccard token overlap
        tokens1 = set(re.findall(r'\b\w{3,}\b', text1.lower()))
        tokens2 = set(re.findall(r'\b\w{3,}\b', text2.lower()))
        if not tokens1 or not tokens2:
            return 0.0
        return len(tokens1.intersection(tokens2)) / len(tokens1.union(tokens2))

    def run(self, context: Dict[str, Any]) -> Dict[str, Any]:
        description = context.get("description", "").strip()
        lat = context.get("latitude", 0.0)
        lon = context.get("longitude", 0.0)
        disaster_type = context.get("predicted_disaster_type", context.get("disaster_type", "Other"))
        existing_reports = context.get("existing_reports", [])

        is_fake = False
        fake_reasons = []
        credibility_score = 1.0
        model_source = "Heuristic Rule Checks"

        # 1. Machine Learning Fake & Spam Detection
        if self.fake_model and description:
            try:
                # 1 = Genuine, 0 = Fake
                pred_genuine = int(self.fake_model.predict([description])[0])
                probs = self.fake_model.predict_proba([description])[0]
                # Probability that report is genuine
                p_genuine = float(probs[1]) if len(probs) > 1 else float(pred_genuine)
                
                credibility_score = round(p_genuine, 3)
                model_source = "Supervised Machine Learning (Balanced Logistic Regression)"

                if pred_genuine == 0 or p_genuine < 0.40:
                    is_fake = True
                    fake_reasons.append(f"Classified as non-emergency / spam by ML model ({int(p_genuine*100)}% genuine confidence)")
            except Exception as e:
                print(f"[VerificationAgent ML Error]: {e}")

        # Rule safety checks
        desc_lower = description.lower()
        metaphor_entertainment_words = [
            "concert", "party", "album", "movie", "song", "trailer", "game", "dj",
            "karaoke", "dance floor", "lit party", "banger", "lol", "rofl", "lmao",
            "actor", "actress", "cinema", "show was fire", "pure fire", "lit af",
            "fire beat", "fire track", "track is fire"
        ]
        has_metaphor = any(w in desc_lower for w in metaphor_entertainment_words)
        has_life_threat = any(w in desc_lower for w in [
            "trapped", "injured", "injuries", "casualty", "casualties", "dead",
            "buried", "bleeding", "rescue needed", "evacuate", "evacuation",
            "ambulance", "submerged", "hospital", "fire brigade", "ndrf"
        ])
        if has_metaphor and not has_life_threat:
            is_fake = True
            fake_reasons.append("Flagged as metaphorical social media expression / non-emergency entertainment post")
            credibility_score = min(credibility_score, 0.25)

        if len(description) < 8:
            is_fake = True
            fake_reasons.append("Excessively short description (< 8 chars)")
            credibility_score = min(credibility_score, 0.2)

        if not (-90.0 <= lat <= 90.0 and -180.0 <= lon <= 180.0) or (abs(lat) < 0.0001 and abs(lon) < 0.0001):
            is_fake = True
            fake_reasons.append("Uncalibrated GPS coordinate (0.0, 0.0)")
            credibility_score = min(credibility_score, 0.3)

        # 2. Semantic Vector + Geospatial Duplicate Clustering
        duplicate_of_id: Optional[int] = None
        closest_distance_km: Optional[float] = None
        duplicate_details: Optional[Dict[str, Any]] = None

        if not is_fake and existing_reports:
            for rep in existing_reports:
                r_id = getattr(rep, "id", None) or rep.get("id")
                r_lat = getattr(rep, "latitude", None) or rep.get("latitude")
                r_lon = getattr(rep, "longitude", None) or rep.get("longitude")
                r_desc = getattr(rep, "description", None) or rep.get("description")
                r_type = getattr(rep, "disaster_type", None) or rep.get("disaster_type")
                r_status = getattr(rep, "status", None) or rep.get("status")

                if r_id and r_lat is not None and r_lon is not None and r_status != "Resolved":
                    dist_km = haversine_km(lat, lon, r_lat, r_lon)
                    cos_sim = self.compute_cosine_similarity(description, r_desc or "")

                    is_proximate = dist_km <= 1.5
                    is_semantic_match = cos_sim >= 0.30
                    is_type_match = (r_type and disaster_type and r_type.lower() == disaster_type.lower())

                    if is_proximate and (is_semantic_match or (dist_km <= 0.6 and is_type_match)):
                        duplicate_of_id = r_id
                        closest_distance_km = round(dist_km, 2)
                        duplicate_details = {
                            "original_report_id": r_id,
                            "distance_km": closest_distance_km,
                            "similarity_score": round(cos_sim, 2),
                            "existing_description_snippet": (r_desc[:60] + "...") if r_desc else ""
                        }
                        break

        is_duplicate = duplicate_of_id is not None
        status = "Flagged Fake" if is_fake else ("Duplicate Detected" if is_duplicate else "Verified Genuine")

        output = {
            "is_fake": is_fake,
            "verification_score": credibility_score,
            "verification_model": model_source,
            "is_duplicate": is_duplicate,
            "duplicate_of_id": duplicate_of_id,
            "duplicate_details": duplicate_details,
            "fake_reasons": fake_reasons,
            "status": status
        }

        if is_fake:
            reasoning = f"Report flagged as potential fake/spam using {model_source}: {'; '.join(fake_reasons)}."
        elif is_duplicate:
            reasoning = (
                f"Duplicate detected via TF-IDF semantic vector similarity ({int(duplicate_details['similarity_score']*100)}%) "
                f"and spatial proximity ({closest_distance_km} km to active Incident #{duplicate_of_id}). Prevents double-dispatch."
            )
        else:
            reasoning = f"Report verified as authentic citizen emergency broadcast by {model_source} (Authenticity score: {int(credibility_score*100)}%)."

        return self.log_step(status=status, output=output, reasoning=reasoning)
