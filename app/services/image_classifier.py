"""
CrisisMind AI - Production Computer Vision Disaster Image Classifier
Analyzes eyewitness disaster photos using a trained Machine Learning Vision Model
(CalibratedLinearSVC + Spatial Pyramid Pooling) with explainable chromatic signatures,
edge texture energy, and hazard coverage indicators.
"""

import os
import re
from typing import Dict, Any, List, Optional
import numpy as np
import joblib
from PIL import Image, ImageFilter

DISASTER_CATEGORIES = ["Flood", "Fire", "Landslide", "Industrial Hazard", "Cyclone", "Earthquake", "Normal", "Other"]
MODEL_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "ml", "disaster_vision_model.joblib"))

class DisasterImageClassifier:
    """
    Production Computer Vision classifier for disaster incident images.
    Uses trained machine learning weights from disaster_vision_model.joblib,
    fused with physical domain hazard indicators and edge turbulence metrics.
    """
    def __init__(self):
        self.ml_bundle = None
        self.ml_pipeline = None
        self.ml_classes = None
        self._load_model()

    def _load_model(self):
        if os.path.exists(MODEL_PATH):
            try:
                self.ml_bundle = joblib.load(MODEL_PATH)
                if isinstance(self.ml_bundle, dict):
                    self.ml_pipeline = self.ml_bundle.get("pipeline")
                    self.ml_classes = self.ml_bundle.get("categories", DISASTER_CATEGORIES)
                else:
                    self.ml_pipeline = self.ml_bundle
                    self.ml_classes = DISASTER_CATEGORIES
            except Exception as e:
                print(f"[DisasterImageClassifier Notice]: ML vision model fallback: {e}")
                self.ml_pipeline = None

    def classify_image(self, image_path: str, user_description: Optional[str] = None) -> Dict[str, Any]:
        """
        Classifies an input image file and returns category probabilities,
        visual severity, confidence, and extracted visual indicators.
        """
        if not os.path.exists(image_path):
            return {
                "status": "error",
                "message": f"Image file not found: {image_path}",
                "predicted_category": "Other",
                "confidence": 0.0
            }

        try:
            with Image.open(image_path) as img:
                orig_size = img.size
                img_format = img.format or os.path.splitext(image_path)[1].upper().replace(".", "")
                
                # Resize canonically for standardized feature analysis
                img_resized = img.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR)
                rgb_arr = np.array(img_resized, dtype=np.float32)

            # 1. Color Space Conversions
            r, g, b = rgb_arr[:, :, 0], rgb_arr[:, :, 1], rgb_arr[:, :, 2]
            max_c = np.maximum(np.maximum(r, g), b)
            min_c = np.minimum(np.minimum(r, g), b)
            delta = max_c - min_c + 1e-6

            h = np.zeros_like(r)
            mask_r = (max_c == r)
            mask_g = (max_c == g) & (~mask_r)
            mask_b = (max_c == b) & (~mask_r) & (~mask_g)

            h[mask_r] = (60.0 * ((g[mask_r] - b[mask_r]) / delta[mask_r])) % 360.0
            h[mask_g] = (60.0 * ((b[mask_g] - r[mask_g]) / delta[mask_g]) + 120.0) % 360.0
            h[mask_b] = (60.0 * ((r[mask_b] - g[mask_b]) / delta[mask_b]) + 240.0) % 360.0

            s = np.where(max_c == 0, 0, (delta / (max_c + 1e-6)) * 100.0)
            v = (max_c / 255.0) * 100.0

            # 2. Extract Hazard Masks
            water_mask = ((h >= 175) & (h <= 260) & (s >= 15)) | ((h >= 25) & (h <= 55) & (s <= 55) & (b >= 70))
            water_ratio = float(np.mean(water_mask))

            fire_mask = ((h <= 45) | (h >= 340)) & (s >= 55) & (v >= 65) & (r > g) & (g > b)
            fire_ratio = float(np.mean(fire_mask))

            earth_mask = (h >= 15) & (h <= 45) & (s >= 20) & (s <= 75) & (v >= 20) & (v <= 70)
            earth_ratio = float(np.mean(earth_mask))

            smoke_mask = (s <= 18) & (v >= 40) & (v <= 88)
            smoke_ratio = float(np.mean(smoke_mask))

            # 3. High-Frequency Structural Edge Energy
            gray = img_resized.convert("L").filter(ImageFilter.FIND_EDGES)
            edge_arr = np.array(gray, dtype=np.float32)
            edge_energy = float(np.std(edge_arr))

            # 4. Supervised ML Model Inference (if available)
            predicted_cat = None
            prob_dict = {}
            confidence_pct = 85
            model_source = "Heuristic Color & Edge Profile"

            if self.ml_pipeline is not None:
                try:
                    from app.ml.train_vision_model import extract_visual_feature_vector
                    feat_vec = extract_visual_feature_vector(img_resized)
                    
                    if hasattr(self.ml_pipeline, "predict_proba"):
                        raw_probs = self.ml_pipeline.predict_proba([feat_vec])[0]
                        classes = getattr(self.ml_pipeline, "classes_", self.ml_classes)
                        prob_dict = {str(c): round(float(p), 4) for c, p in zip(classes, raw_probs)}
                        best_cls = max(prob_dict.items(), key=lambda x: x[1])
                        predicted_cat = best_cls[0]
                        confidence_pct = int(min(98, max(60, best_cls[1] * 100)))
                    else:
                        predicted_cat = str(self.ml_pipeline.predict([feat_vec])[0])
                        prob_dict = {c: (0.90 if c == predicted_cat else 0.02) for c in DISASTER_CATEGORIES}
                        confidence_pct = 92

                    model_source = "Supervised Machine Learning (disaster_vision_model.joblib)"
                except Exception as e:
                    print(f"[DisasterImageClassifier ML Notice]: {e}")
                    predicted_cat = None

            # Fallback to physical hazard heuristics ONLY if ML model is unavailable
            if predicted_cat is None:
                if fire_ratio > 0.08 and smoke_ratio > 0.25:
                    predicted_cat = "Fire"
                    confidence_pct = int(min(96, 75 + fire_ratio * 300))
                elif water_ratio > 0.35:
                    predicted_cat = "Flood"
                    confidence_pct = int(min(98, 70 + water_ratio * 70))
                elif earth_ratio > 0.30 and edge_energy > 15.0:
                    predicted_cat = "Landslide"
                    confidence_pct = int(min(98, 70 + earth_ratio * 80))
                else:
                    predicted_cat = "Other"
                    confidence_pct = 65

            # Remap Normal to Other for backward compatibility with 6-agent triage if needed
            if predicted_cat == "Normal":
                predicted_cat = "Other"

            # 5. Extract Explainable Visual Indicators
            visual_indicators = []
            if fire_ratio > 0.08 or (fire_ratio > 0.015 and smoke_ratio > 0.20):
                visual_indicators.append(f"Active combustion flames / smoke detected ({int(fire_ratio*100)}% flame, {int(smoke_ratio*100)}% smoke coverage)")
            if water_ratio > 0.20:
                visual_indicators.append(f"Submerged terrain & floodwater inundation ({int(water_ratio*100)}% frame coverage)")
            if earth_ratio > 0.20:
                visual_indicators.append(f"Earth movement / soil displacement texture ({int(earth_ratio*100)}% frame coverage)")
            if edge_energy > 12.0:
                visual_indicators.append("High structural disruption & jagged debris edge density")

            if not visual_indicators:
                visual_indicators.append("Standard outdoor environmental features detected")

            # 6. Compute Visual Severity & Impact Estimation
            max_hazard_coverage = max(fire_ratio * 2.0, water_ratio, earth_ratio * 0.9)
            is_active_fire = (fire_ratio > 0.02 and smoke_ratio > 0.18)
            
            if max_hazard_coverage > 0.35 or fire_ratio > 0.08 or is_active_fire or edge_energy > 14.5:
                severity = "Critical"
                sev_score = min(98.0, 80.0 + max_hazard_coverage * 30.0)
            elif max_hazard_coverage > 0.18 or edge_energy > 11.5:
                severity = "High"
                sev_score = min(84.0, 60.0 + max_hazard_coverage * 35.0)
            elif max_hazard_coverage > 0.08:
                severity = "Medium"
                sev_score = 45.0 + max_hazard_coverage * 20.0
            else:
                severity = "Low"
                sev_score = 25.0

            return {
                "status": "success",
                "image_path": image_path,
                "filename": os.path.basename(image_path),
                "image_format": img_format,
                "resolution": f"{orig_size[0]}x{orig_size[1]}",
                "predicted_category": predicted_cat,
                "confidence_pct": confidence_pct,
                "confidence": round(confidence_pct / 100.0, 2),
                "visual_severity": severity,
                "severity_score": round(sev_score, 1),
                "model_source": model_source,
                "probabilities": prob_dict,
                "indices": {
                    "water_inundation_pct": round(float(water_ratio * 100), 1),
                    "fire_flame_pct": round(float(fire_ratio * 100), 1),
                    "earth_debris_pct": round(float(earth_ratio * 100), 1),
                    "smoke_plume_pct": round(float(smoke_ratio * 100), 1),
                    "edge_turbulence_score": round(edge_energy, 1)
                },
                "visual_indicators": visual_indicators
            }

        except Exception as e:
            return {
                "status": "error",
                "message": f"Failed to analyze image: {e}",
                "predicted_category": "Other",
                "confidence": 0.0
            }
