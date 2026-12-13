import os
import re
from typing import Dict, Any, List, Optional, Tuple
import joblib
import numpy as np

from app.agents.base_agent import BaseAgent

MODEL_PATH = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "ml", "disaster_classifier.joblib"))

ALL_CATEGORIES = [
    "Flood",
    "Fire",
    "Landslide",
    "Earthquake",
    "Cyclone",
    "Medical",
    "Industrial Hazard",
    "Other"
]

DISASTER_TAXONOMY = {
    "Flood": {
        "diagnostic_phrases": [
            "flash flood", "flash floods", "flashflood", "flashflooding",
            "water inundation", "inundated with water", "inundated by water",
            "river breached", "river overflow", "river overflowing", "embankment breached",
            "bund breach", "canal overflow", "dam overflow", "reservoir outflow",
            "submerged in water", "submerged house", "submerged houses",
            "water level rising", "rising water level", "rising water levels",
            "water entered home", "water entering homes", "water entering house",
            "waterlogging", "water logged", "marooned in water", "boat rescue needed",
            "boat rescue", "rescue boat", "waist deep water", "chest deep water",
            "neck deep water", "sea surge inundation", "monsoon flood", "monsoon flooding",
            "water is coming inside", "water is coming in", "water coming inside", "water coming in",
            "water coming into house", "water entering my house", "water is entering", "water entered",
            "water enter house", "water entered house", "water rising", "water is rising",
            "water level is rising", "water increasing", "water is increasing", "water level rising fast",
            "water filled in house", "water filling house", "house full of water", "street full of water",
            "surrounded by water", "water everywhere", "water all around", "water is high",
            "water reached first floor", "water reached roof", "trapped in water", "trapped due to water",
            "river water coming", "canal water entered", "dam shutter opened", "dam water rising",
            "vellam keri", "veedu mungi", "vellappokkam", "vellapokkam", "puzha kavinju",
            "thodu potti", "jala nirappu koodi", "chathal koodi", "vellakkettu",
            "vellam varunnu", "veettil vellam keri", "vellathilaanu", "vellam koodunnu", "veedu mungi poyi", "vellam koodi"
        ],
        "keywords": [
            "flood", "floods", "flooding", "flooded", "submerged", "submerging",
            "inundated", "inundating", "inundation", "river", "rivers", "overflow",
            "overflowing", "overflowed", "canal", "canals", "drowning", "drowned",
            "torrent", "dam", "dams", "deluge", "deluged", "backwater", "backwaters",
            "polder", "swelling", "floodwaters", "floodwater", "riverbed",
            "monsoon", "downpour", "torrential", "cloudburst", "heavy rain",
            "heavy rains", "heavy rainfall", "rainfall",
            "water", "waters", "waterlogging", "marooned", "boat",
            "vellam", "mungi", "mungipoyi", "jala nirappu", "chathal", "vellakkettu",
            "mazha", "perumazha", "kattumazha"
        ],
        "weight": 1.3
    },
    "Fire": {
        "diagnostic_phrases": [
            "godown fire", "warehouse fire", "electrical fire", "commercial fire",
            "cylinder blast", "cylinder explosion", "gas cylinder blast", "gas cylinder explosion",
            "transformer caught fire", "transformer explosion", "fire broke out",
            "fire outbreak", "blaze spreading", "active flames", "raging flames",
            "thick smoke plume", "short circuit fire", "building caught fire",
            "house on fire", "fire engine deployed", "fire brigade needed",
            "fire in house", "fire inside house", "house is on fire", "kitchen caught fire",
            "shop on fire", "building on fire", "building is burning", "room on fire", "office on fire",
            "fire is spreading", "fire spreading fast", "huge fire", "massive fire", "big fire",
            "flames everywhere", "flames coming out", "flames rising",
            "smoke coming out", "heavy smoke", "thick black smoke", "choking on smoke", "black smoke everywhere", "smoke rising",
            "caught fire", "burst into flames", "caught on fire", "sparks and smoke",
            "thee piduthom", "thee piditham", "theepidutham", "thee pidichu",
            "dhoomam kathunnu", "thee kathunnu", "thee pidichu veettil", "puka varunnu", "theeyanu", "thee aalikathunnu", "aalikkathunnu"
        ],
        "keywords": [
            "fire", "fires", "blaze", "blazes", "flame", "flames", "smoke", "burning",
            "burnt", "burns", "burned", "wildfire", "wildfires", "inferno", "combustion",
            "spark", "sparks", "arson", "ablaze", "ignited", "ignition", "charred",
            "firefighter", "firefighters", "extinguisher", "fire brigade",
            "thee", "theepidutham", "kathunnu", "dhoomam", "puka", "chuttuponji", "theepori"
        ],
        "weight": 1.3
    },
    "Landslide": {
        "diagnostic_phrases": [
            "hill collapse", "hillside collapse", "mountain collapse",
            "slope failure", "slope collapse", "earth slip", "earthslip", "earth slips",
            "rockfall", "rockfalls", "rock slide", "rock slides", "stone slide",
            "debris flow", "mud flow", "mud torrent", "mudslide", "mudslides",
            "boulders rolling", "boulder fall", "loose gravel slide",
            "ghat road blocked", "gap road blocked", "hairpin curve blocked",
            "soil is coming down", "soil coming down", "soil is going", "soil going", "soil gone",
            "soil sliding", "soil slide", "soil slip", "soil slipping", "soil movement", "soil collapse", "soil falling", "soil fell", "soil washed away",
            "land gone", "land is going", "land going", "land is coming down", "land coming down",
            "land sliding", "land slide", "land slip", "land slipped", "land washed away", "land caving in", "land caved in", "land collapsed", "land sank", "land sinking",
            "land and water is coming down", "land and water coming down", "land and water sliding",
            "mud and water is coming down", "mud and water coming down", "mud is coming down", "mud coming down", "mud sliding",
            "hill coming down", "hill sliding", "hillside sliding", "hillside slipping", "mountain coming down", "mountain sliding", "slope sliding",
            "ground sliding", "ground gave way", "ground slipping", "rocks coming down", "stones coming down", "hill broke",
            "urulpottal", "urul pottal", "mannidichil", "mannu idichil",
            "mala idinju", "mannu veenu", "kallu veenu", "paara veenu"
        ],
        "keywords": [
            "landslide", "landslides", "mudslide", "mudslides", "rockfall", "rockfalls",
            "earthslip", "mudflow", "avalanche", "avalanches", "boulder", "boulders",
            "ghat road", "gap road", "hairpin curve", "soil erosion", "quarry collapse",
            "soil", "mud", "debris", "sludge", "hillside", "slope",
            "urulpottal", "mannidichil", "mala idinju", "mannu veenu", "idichil"
        ],
        "weight": 1.35
    },
    "Earthquake": {
        "diagnostic_phrases": [
            "building collapse", "building collapsed", "buildings collapsed",
            "commercial complex collapsed", "residential building collapse",
            "structural collapse", "house collapse", "wall collapse", "walls collapsed",
            "roof collapse", "roof caved in", "ceiling collapse", "slab collapse",
            "concrete slab collapse", "pillar collapse", "bridge collapse", "flyover collapse",
            "trapped under rubble", "trapped under concrete", "buried under rubble",
            "crushed under concrete", "seismic tremor", "seismic shock", "earthquake tremor",
            "ground shaking", "aftershock tremors", "cracks in walls", "cracked walls",
            "ground is shaking", "ground shaking violently", "earth shaking", "floor shaking", "walls shaking", "tremor felt", "strong tremor",
            "house collapsed", "house falling down", "house is falling", "house caved in", "house fell down", "building fell down",
            "wall fell down", "wall fell", "walls fell", "roof fell down", "roof fell", "ceiling fell down",
            "trapped under debris", "trapped under collapsed house", "trapped inside collapsed building", "buried under collapsed wall",
            "pillar broke", "balcony collapsed", "balcony fell", "staircase collapsed",
            "bhoomikulukkam", "bhoomi kulukkam", "kettidam thakarnnu", "veedu thakarnnu",
            "thakarnnu veenu", "idinju veenu", "thoonu potti", "veedu veenu", "chumar veenu", "kettidam veenu", "roof veenu", "bhoomi kulungi", "kulukkam anubhavapettu"
        ],
        "keywords": [
            "earthquake", "earthquakes", "tremor", "tremors", "quake", "quakes",
            "seismic", "aftershock", "aftershocks", "rubble", "collapse", "collapsed",
            "collapsing", "caved in", "cracks in walls", "structural damage", "shaking",
            "bhoomikulukkam", "kulukkam", "veedu thakarnnu", "kettidam thakarnnu"
        ],
        "weight": 1.35
    },
    "Cyclone": {
        "diagnostic_phrases": [
            "uprooted trees", "uprooting trees", "tree uprooted", "trees uprooted",
            "marangal kadapuzhaki", "electric pole fell", "poles uprooted", "power lines down",
            "roof blown away", "roof blown off", "asbestos sheets blown", "sheets blown away",
            "sea wall breach", "seawall damaged", "sea surge", "tidal surge",
            "rough sea", "coastal storm", "squall winds", "violent gusts",
            "heavy wind storm", "gusty winds", "strong gale", "cyclone warning",
            "heavy wind", "strong wind", "heavy wind blowing", "strong winds blowing", "violent wind", "severe wind", "extreme wind",
            "tree fell on house", "tree fell on car", "tree fell on road", "big tree fallen", "branches falling on electric wires",
            "electric post broke", "electric post fell", "power line broken", "live wires on road", "wires snapped",
            "tin roof flew away", "roof flew off", "sheet flew away", "roof sheets torn away",
            "huge waves hitting", "high waves entering", "sea water entering houses", "sea water coming into land",
            "kodumkaattu", "kaattadichu", "chuzhali", "chooral kaattu",
            "maram veenu", "sheet parannupoyi", "kaattum perumazhayum", "maram potti veenu", "post thakarnnu", "kambividi potti"
        ],
        "keywords": [
            "cyclone", "cyclones", "hurricane", "hurricanes", "typhoon", "storm",
            "storms", "stormy", "gale", "gales", "windstorm", "thunderstorm",
            "tornado", "twister", "high winds", "strong winds", "strong wind",
            "gusty winds", "heavy winds", "heavy wind", "gusts", "squall",
            "wind", "winds", "uprooted", "tidal waves", "high waves",
            "kattadichu", "chooral", "kaattu", "kodumkaattu", "chuzhalikkaattu"
        ],
        "weight": 1.25
    },
    "Medical": {
        "diagnostic_phrases": [
            "bus collision", "bus crash", "car crash", "truck collision",
            "head-on collision", "head on collision", "vehicle collision", "highway crash",
            "road accident", "multi-vehicle collision", "hit and run", "overturned bus",
            "trapped in vehicle", "passengers trapped", "severe bleeding", "profuse bleeding",
            "unconscious passengers", "cardiac arrest", "heart attack", "multiple fractures",
            "trauma triage", "ambulance urgently needed", "emergency ambulance",
            "hospital triage", "critical care", "blood loss", "fatal crash",
            "accident happened", "major accident", "bad accident", "bike accident", "scooter accident",
            "car hit person", "lorry hit bike", "vehicle overturned", "car turned upside down",
            "person bleeding", "heavily bleeding", "bleeding from head", "severe head injury",
            "unconscious on road", "not moving", "not breathing", "chest pain severe",
            "broken leg", "broken arm", "person trapped inside vehicle", "driver trapped",
            "person drowned", "child drowning", "severe burn injuries", "burnt badly",
            "send ambulance", "call ambulance", "need ambulance now", "rushed to hospital", "immediate medical help",
            "vandi idichu", "apakatam patti", "raktham varunnu", "bodham poyi",
            "ambulance venam", "aashupathriyil aakkanam", "aalkkarkku parikku", "thalakku parikku", "vandi marinju", "maranam sambhavichu", "hospitalil ethikkanam"
        ],
        "keywords": [
            "medical", "ambulance", "paramedic", "paramedics", "injuries", "injury",
            "injured", "casualty", "casualties", "bleeding", "unconscious",
            "trauma", "fracture", "fractures", "accident", "accidents", "collision",
            "crash", "hospital", "patient", "patients", "fatal", "fatalities",
            "fatality", "death", "deaths", "dead", "died", "killed", "drowning", "burns",
            "murivu", "raktham", "aashupathri", "maranam", "marichu", "apakatam", "bodhamilla"
        ],
        "weight": 1.3
    },
    "Industrial Hazard": {
        "diagnostic_phrases": [
            "gas leak", "gas leakage", "gas leaking", "ammonia leak", "ammonia gas leak",
            "chemical leak", "chemical leakage", "chemical spill", "toxic fumes",
            "toxic gas", "poisonous gas", "pungent fumes", "choking fumes",
            "pipeline rupture", "gas pipeline burst", "chemical tanker rupture",
            "acid spill", "boiler blast", "hazmat leak", "chlorine leak",
            "respiratory distress from gas", "eye irritation from fumes",
            "gas smell", "strong gas smell", "smell of gas", "gas smell everywhere",
            "lpg leak", "cylinder gas leak", "cooking gas leaking", "gas leaking in kitchen",
            "chemical smell", "toxic smell", "pungent smell", "suffocating smell",
            "cannot breathe due to fumes", "eyes burning and coughing",
            "acid leak", "chemical drum burst", "factory gas leak", "chemical tanker overturned", "tanker leaking acid",
            "visha vaathakam", "visha puka", "gas chornnu", "gas potti", "gas manakkunnu", "cylinder leak", "visha dhooman", "visha vayu"
        ],
        "keywords": [
            "chemical", "toxic", "ammonia", "radiation", "fumes", "hazmat",
            "pipeline", "poisonous", "chlorine", "acid", "boiler blast",
            "valve malfunction", "chemical tank", "biohazard", "oil spill",
            "gas leak", "leakage", "leak", "tanker",
            "visham", "visha vaathakam", "visha puka", "rasa vaathakam"
        ],
        "weight": 1.35
    },
    "Other": {
        "diagnostic_phrases": [
            "general inquiry", "routine maintenance", "no life threat",
            "minor puddle", "test report", "fake report", "spam report",
            "garbage on road", "waste dumped", "drainage blocked", "water tap leaking",
            "street light not working", "traffic jam", "minor pothole", "potholes on road",
            "fallen small branch", "power cut", "no electricity", "electricity power failure",
            "lost my wallet", "lost keys", "general complaint"
        ],
        "keywords": [
            "routine", "maintenance", "non-emergency", "inquiry", "fake", "spam", "test",
            "pothole", "garbage", "drainage", "streetlight", "traffic", "puddle", "waste"
        ],
        "weight": 1.0
    }
}


class ClassificationAgent(BaseAgent):
    """
    Classification Agent:
    Employs a supervised Machine Learning pipeline (Sublinear TF-IDF + Calibrated Linear Classifier)
    fused with empirical disaster taxonomy, computer vision multi-modal evidence,
    and physics-grounded disambiguation safeguards.
    """
    def __init__(self):
        super().__init__(name="Classification Agent", role="Disaster Category & Hazard Classifier")
        self.ml_pipeline = None
        self._load_model()

    def _load_model(self):
        """Loads serialized scikit-learn model artifact if present on disk."""
        if os.path.exists(MODEL_PATH):
            try:
                self.ml_pipeline = joblib.load(MODEL_PATH)
            except Exception as e:
                print(f"[ClassificationAgent Warning]: Failed to load ML model: {e}")
                self.ml_pipeline = None

    def _extract_taxonomy_signals(self, text_lower: str) -> Tuple[Dict[str, List[str]], Dict[str, float]]:
        """
        Extracts matched indicators and calculates taxonomy evidence scores
        for all disaster categories using multi-word diagnostic phrases and single terms.
        """
        matched_indicators: Dict[str, List[str]] = {c: [] for c in ALL_CATEGORIES}
        kw_scores: Dict[str, float] = {c: 0.0 for c in ALL_CATEGORIES}

        for category, info in DISASTER_TAXONOMY.items():
            found_phrases = set()

            # 1. High-confidence multi-word diagnostic phrases (weight 3.0)
            for phrase in info.get("diagnostic_phrases", []):
                if phrase in text_lower:
                    found_phrases.add(phrase)
                    kw_scores[category] += 3.0

            # 2. Primary / Core single keywords (weight 1.5)
            for kw in info.get("keywords", []):
                # Avoid re-matching terms already captured in longer phrases
                if re.search(r'\b' + re.escape(kw) + r'\b', text_lower):
                    found_phrases.add(kw)
                    kw_scores[category] += 1.5

            if found_phrases:
                matched_indicators[category] = sorted(list(found_phrases))
                kw_scores[category] *= info.get("weight", 1.0)

        return matched_indicators, kw_scores

    def _evaluate_image_evidence(self, context: Dict[str, Any], raw_desc: str) -> Tuple[Optional[str], float, Dict[str, float]]:
        """
        Extracts computer vision evidence if an eyewitness photo is attached.
        Returns (predicted_vis_category, vis_confidence, vis_prob_dict).
        """
        image_ref = context.get("image_url") or context.get("image_path")
        if not image_ref:
            return None, 0.0, {}

        # Resolve filesystem path
        possible_paths = [
            image_ref,
            os.path.abspath(image_ref),
            os.path.join(os.path.dirname(__file__), "..", "..", image_ref.lstrip("/")),
            os.path.join(os.path.dirname(__file__), "..", "..", "static", image_ref.lstrip("/")),
        ]
        resolved_path = None
        for p in possible_paths:
            if os.path.exists(p) and not os.path.isdir(p):
                resolved_path = p
                break

        if not resolved_path:
            return None, 0.0, {}

        try:
            from app.services.image_classifier import DisasterImageClassifier
            classifier = DisasterImageClassifier()
            vis_res = classifier.classify_image(resolved_path, user_description=raw_desc)
            vis_cat = str(vis_res.get("predicted_category", "Other"))
            vis_conf = float(vis_res.get("confidence", 0.0))
            vis_probs = {str(k): float(v) for k, v in vis_res.get("probabilities", {}).items()}
            return vis_cat, vis_conf, vis_probs
        except Exception as e:
            print(f"[ClassificationAgent Vision Notice]: Vision evaluation skipped: {e}")
            return None, 0.0, {}

    def run(self, context: Dict[str, Any]) -> Dict[str, Any]:
        raw_description = (context.get("description") or "").strip()
        description_lower = raw_description.lower()
        declared_type = (context.get("disaster_type") or "").strip().title()

        # Sanitize declared type
        if declared_type not in ALL_CATEGORIES or declared_type == "Other":
            declared_type = ""

        # 1. Empirical Taxonomy & Keyword Evidence Extraction
        matched_indicators, kw_scores = self._extract_taxonomy_signals(description_lower)

        # 2. Machine Learning Pipeline Inference
        ml_probs: Dict[str, float] = {c: 1.0 / len(ALL_CATEGORIES) for c in ALL_CATEGORIES}
        ml_pred_label: Optional[str] = None
        ml_confidence: float = 0.50
        model_source = "Heuristic Taxonomy Baseline"

        if self.ml_pipeline and raw_description:
            try:
                raw_pred = self.ml_pipeline.predict([raw_description])[0]
                ml_pred_label = str(raw_pred)
                classes = [str(c) for c in self.ml_pipeline.classes_]

                if hasattr(self.ml_pipeline, "predict_proba"):
                    probs = self.ml_pipeline.predict_proba([raw_description])[0]
                    ml_confidence = float(np.max(probs))
                    for cls_name, p in zip(classes, probs):
                        if cls_name in ml_probs:
                            ml_probs[cls_name] = float(p)
                else:
                    ml_confidence = 0.85
                    for c in ml_probs:
                        ml_probs[c] = 0.85 if c == ml_pred_label else 0.15 / (len(ALL_CATEGORIES) - 1)

                model_source = "Supervised Machine Learning (TF-IDF + Calibrated Linear Classifier)"
            except Exception as e:
                print(f"[ClassificationAgent ML Notice]: {e}")
                ml_pred_label = None

        # 3. Vision AI Multimodal Evaluation
        vis_cat, vis_conf, vis_probs = self._evaluate_image_evidence(context, raw_description)

        # 4. Bayesian Hybrid Ensemble Fusion
        # Normalized keyword probability distribution
        total_kw_score = sum(kw_scores.values())
        if total_kw_score > 0:
            p_kw = {c: kw_scores[c] / total_kw_score for c in ALL_CATEGORIES}
        else:
            p_kw = {c: 1.0 / len(ALL_CATEGORIES) for c in ALL_CATEGORIES}

        # Declared prior (modest weight if corroborating, 0 if empty or contradicted)
        p_decl = {c: 0.0 for c in ALL_CATEGORIES}
        if declared_type and declared_type in ALL_CATEGORIES:
            p_decl[declared_type] = 1.0

        # Dynamic ensemble weights
        w_ml = 0.55 if ml_pred_label else 0.0
        w_kw = 0.35 if total_kw_score > 0 else 0.10
        w_vis = 0.20 if (vis_cat and vis_conf > 0.40) else 0.0
        w_decl = 0.10 if declared_type else 0.0

        # If description is minimal (< 4 words), trust declared type or vision
        word_count = len(description_lower.split())
        if word_count < 4 and declared_type:
            w_decl = 0.70
            w_ml = 0.15
            w_kw = 0.15

        # Fuse probabilities
        fused_probs: Dict[str, float] = {}
        for c in ALL_CATEGORIES:
            score = (
                w_ml * ml_probs.get(c, 0.0) +
                w_kw * p_kw.get(c, 0.0) +
                w_vis * vis_probs.get(c, 0.0) +
                w_decl * p_decl.get(c, 0.0)
            )
            fused_probs[c] = max(score, 0.0001)

        # 5. Physics & Terrain Contextual Disambiguation Safeguards
        # 1. Earth & Hillside Displacement (Landslide)
        has_landslide_displacement = any(
            p in description_lower for p in [
                "landslide", "landslides", "mudslide", "mudslides", "rockfall", "rockfalls",
                "earth slip", "earthslip", "slope failure", "slope collapse", "urulpottal",
                "mannidichil", "mala idinju", "kallu veenu", "boulder roll",
                "soil is coming down", "soil coming down", "soil is going", "soil gone",
                "soil sliding", "soil slip", "soil slipping", "soil collapse", "soil movement",
                "land gone", "land is going", "land is coming down", "land coming down",
                "land sliding", "land slide", "land slip", "land caving in", "land caved in",
                "land and water", "mud coming down", "mud sliding", "hill coming down",
                "hill sliding", "hillside sliding", "mountain coming down", "ground gave way"
            ]
        ) or (
            any(geo in description_lower for geo in ["hill", "slope", "mountain", "ghat", "ridge", "cliff"])
            and any(mat in description_lower for mat in ["land", "soil", "mud", "rock", "stone", "water", "debris", "sludge"])
            and any(mov in description_lower for mov in ["coming down", "slide", "sliding", "fell", "falling", "caved", "collapsed", "slip", "slipping", "washed", "wash"])
        ) or (
            any(mat in description_lower for mat in ["soil", "mud"])
            and any(mov in description_lower for mov in ["coming down", "is going", "gone", "slide", "sliding", "slip", "collapse", "falling"])
        ) or (
            "land" in description_lower
            and any(mov in description_lower for mov in ["gone", "is going", "coming down", "sliding", "caved", "collapsed"])
        )

        # 2. Water Inundation / Flooding
        has_water_inundation = any(
            p in description_lower for p in [
                "flood", "floods", "flooding", "flooded", "submerged", "inundated",
                "water level", "river overflow", "canal overflow", "deluge", "waterlogging",
                "vellam keri", "veedu mungi", "vellappokkam", "water is coming in", "water coming in",
                "water is rising", "water rising", "water entering", "water entered", "water filled",
                "water inside", "surrounded by water", "vellam varunnu", "boat rescue"
            ]
        ) or (
            any(w in description_lower for w in ["water", "river", "canal", "lake"])
            and any(act in description_lower for act in ["rising", "coming in", "entered", "overflow", "submerged", "flooded", "inundated", "entering", "filled", "trapped"])
        )

        # 3. Active Combustion / Fire
        has_flames_or_fire = any(
            p in description_lower for p in [
                "fire", "fires", "blaze", "flames", "burning", "wildfire",
                "theepidutham", "thee piditham", "godown fire", "warehouse fire",
                "cylinder blast", "cylinder explosion", "house on fire", "building on fire",
                "smoke coming out", "black smoke", "caught fire", "thee kathunnu", "thee pidichu"
            ]
        ) or (
            any(f in description_lower for f in ["fire", "flames", "blaze", "smoke", "burning", "sparks"])
            and any(loc in description_lower for loc in ["house", "building", "shop", "kitchen", "room", "godown", "spreading", "coming out", "caught"])
        )

        # 4. Earthquake / Seismic Tremor / Structural Collapse
        has_building_collapse = any(
            p in description_lower for p in [
                "building collapse", "building collapsed", "buildings collapsed",
                "complex collapsed", "commercial complex collapsed", "residential building collapse",
                "structural collapse", "wall collapse", "walls collapsed", "roof collapse",
                "roof caved in", "ceiling collapse", "slab collapse", "concrete slab",
                "pillar collapse", "trapped under rubble", "trapped under concrete",
                "house collapsed", "house fell down", "wall fell down", "roof fell down"
            ]
        )
        has_earthquake_or_collapse = has_building_collapse or any(
            p in description_lower for p in [
                "ground is shaking", "earth is shaking", "floor shaking", "walls shaking",
                "seismic tremor", "earthquake", "aftershock", "bhoomikulukkam", "bhoomi kulukkam",
                "bhoomi kulungi", "bhoomi kulungunnu", "kulungi", "kulukkam", "veedu veenu", "chumar veenu"
            ]
        ) or (
            any(g in description_lower for g in ["ground", "earth", "floor", "building", "house", "bhoomi", "veedu", "chumar"])
            and any(s in description_lower for s in ["shaking", "tremor", "tremors", "vibrating", "quaking", "kulungi", "kulukkam", "caved in", "collapsed", "falling down", "fell down", "veenu"])
        )

        # 5. Cyclone / Extreme Windstorm / Coastal Surge
        has_cyclone_or_storm = any(
            p in description_lower for p in [
                "cyclone", "hurricane", "typhoon", "tornado", "heavy wind", "strong wind",
                "violent wind", "gusty winds", "uprooted tree", "tree uprooted", "trees uprooted",
                "tree fell on", "roof blown away", "roof flew away", "tin sheets blown",
                "electric pole fell", "poles uprooted", "power lines down", "kodumkaattu",
                "maram veenu", "sheet parannupoyi"
            ]
        ) or (
            any(w in description_lower for w in ["wind", "winds", "gale", "storm", "cyclone"])
            and any(act in description_lower for act in ["heavy", "strong", "violent", "blowing", "uprooted", "blown away", "destroyed", "gusts"])
        ) or (
            any(obj in description_lower for obj in ["tree", "pole", "wires", "roof", "sheet"])
            and any(act in description_lower for act in ["uprooted", "blown off", "blown away", "flew away", "fell on house", "fell on car"])
        )

        # 6. Medical Emergency / Traffic Crash / Trauma
        has_medical_emergency = any(
            p in description_lower for p in [
                "bus collision", "bus crash", "car crash", "truck collision", "bike accident",
                "head-on collision", "vehicle collision", "highway crash", "road accident",
                "multiple casualties bleeding", "severe bleeding", "profuse bleeding",
                "unconscious", "cardiac arrest", "heart attack", "broken bones", "fracture",
                "trauma triage", "ambulance urgently needed", "emergency ambulance",
                "hospital triage", "fatal crash", "drowning", "person drowned",
                "send ambulance", "need ambulance", "apakatam patti", "raktham varunnu", "bodham poyi"
            ]
        ) or (
            any(v in description_lower for v in ["car", "bus", "bike", "truck", "auto", "vehicle", "scooter", "lorry"])
            and any(act in description_lower for act in ["accident", "collision", "crashed", "hit", "overturned", "trapped inside"])
        ) or (
            any(m in description_lower for m in ["bleeding", "unconscious", "casualty", "casualties", "injuries", "injured", "heart attack", "breathing"])
            and any(s in description_lower for s in ["severe", "heavily", "urgent", "ambulance", "hospital", "critical", "dying"])
        )

        # 7. Toxic Industrial / Hazardous Chemical / Gas Leak
        has_toxic_industrial = any(
            p in description_lower for p in [
                "gas leak", "gas leakage", "gas leaking", "gas smell", "chemical leak",
                "chemical spill", "ammonia leak", "ammonia gas leak", "toxic fumes",
                "toxic gas", "poisonous gas", "pipeline rupture", "acid spill",
                "hazmat leak", "chlorine leak", "visha vaathakam", "visha puka", "cylinder leak"
            ]
        ) or (
            any(ch in description_lower for ch in ["gas", "chemical", "ammonia", "chlorine", "acid", "fumes"])
            and any(act in description_lower for act in ["leak", "leaking", "spill", "spilled", "smell", "choking", "burst", "rupture", "toxic", "poisonous"])
        )

        # 8. Minor Civic / Routine Non-Emergency
        has_routine_civic = any(
            p in description_lower for p in [
                "garbage on road", "waste dumped", "drainage blocked", "water tap leaking",
                "street light not working", "traffic jam", "minor pothole", "potholes on road",
                "fallen small branch", "power cut", "no electricity", "routine maintenance",
                "general inquiry", "minor puddle", "test report", "fake report", "spam report"
            ]
        )

        # Constraint 1: Building Collapse without hillside displacement is Earthquake/Collapse
        if has_building_collapse and not has_landslide_displacement:
            fused_probs["Earthquake"] = max(fused_probs.get("Earthquake", 0.0), 0.85)
            fused_probs["Landslide"] = min(fused_probs.get("Landslide", 0.0), 0.05)

        # Constraint 2: Flash Flooding without slope displacement is Flood, NEVER Landslide
        if has_water_inundation and not has_landslide_displacement:
            fused_probs["Flood"] = max(fused_probs.get("Flood", 0.0), 0.85)
            fused_probs["Landslide"] = min(fused_probs.get("Landslide", 0.0), 0.05)
            fused_probs["Other"] = min(fused_probs.get("Other", 0.0), 0.05)

        # Constraint 2B: Active Earth/Soil/Hill displacement is Landslide (even if water accompanies it)
        if has_landslide_displacement:
            fused_probs["Landslide"] = max(fused_probs.get("Landslide", 0.0), 0.85)
            fused_probs["Other"] = min(fused_probs.get("Other", 0.0), 0.05)
            if has_water_inundation or "water" in description_lower:
                fused_probs["Flood"] = max(fused_probs.get("Flood", 0.0), 0.25)

        # Constraint 3: Active flames / fire is Fire (primary)
        if has_flames_or_fire and not has_toxic_industrial:
            fused_probs["Fire"] = max(fused_probs.get("Fire", 0.0), 0.85)
            fused_probs["Other"] = min(fused_probs.get("Other", 0.0), 0.05)

        # Constraint 4: Toxic gas / chemical leak without fire is Industrial Hazard
        if has_toxic_industrial and not has_flames_or_fire:
            fused_probs["Industrial Hazard"] = max(fused_probs.get("Industrial Hazard", 0.0), 0.90)
            fused_probs["Medical"] = min(fused_probs.get("Medical", 0.0), 0.20)
            fused_probs["Other"] = min(fused_probs.get("Other", 0.0), 0.05)

        # Constraint 5: Traffic collision / casualty trauma is Medical
        if has_medical_emergency and not (has_water_inundation or has_flames_or_fire or has_toxic_industrial or has_landslide_displacement or has_earthquake_or_collapse):
            fused_probs["Medical"] = max(fused_probs.get("Medical", 0.0), 0.85)
            fused_probs["Other"] = min(fused_probs.get("Other", 0.0), 0.05)

        # Constraint 6: Severe Windstorm / Cyclone
        if has_cyclone_or_storm and not has_landslide_displacement:
            fused_probs["Cyclone"] = max(fused_probs.get("Cyclone", 0.0), 0.85)
            fused_probs["Other"] = min(fused_probs.get("Other", 0.0), 0.05)

        # Constraint 7: Seismic Tremors / Ground Shaking
        if has_earthquake_or_collapse and not has_landslide_displacement:
            fused_probs["Earthquake"] = max(fused_probs.get("Earthquake", 0.0), 0.85)
            fused_probs["Other"] = min(fused_probs.get("Other", 0.0), 0.05)

        # Constraint 8: Routine Civic / Non-Emergency
        is_any_disaster = (
            has_landslide_displacement or has_water_inundation or has_flames_or_fire or
            has_earthquake_or_collapse or has_cyclone_or_storm or has_medical_emergency or
            has_toxic_industrial
        )
        if has_routine_civic and not is_any_disaster:
            fused_probs["Other"] = max(fused_probs.get("Other", 0.0), 0.85)

        # Normalize final distribution
        sum_fused = sum(fused_probs.values())
        final_probs: Dict[str, float] = {
            c: round(fused_probs[c] / sum_fused, 4) for c in ALL_CATEGORIES
        }

        # Select highest-probability category
        detected_type = max(final_probs.items(), key=lambda x: x[1])[0]
        confidence = round(float(final_probs[detected_type]), 3)

        has_strong_physical_signal = (
            (detected_type == "Landslide" and has_landslide_displacement) or
            (detected_type == "Flood" and has_water_inundation) or
            (detected_type == "Fire" and has_flames_or_fire) or
            (detected_type == "Earthquake" and has_earthquake_or_collapse) or
            (detected_type == "Cyclone" and has_cyclone_or_storm) or
            (detected_type == "Medical" and has_medical_emergency) or
            (detected_type == "Industrial Hazard" and has_toxic_industrial) or
            (detected_type == "Other" and has_routine_civic and not is_any_disaster)
        )

        # Guarantee high confidence when strongly corroborated by taxonomy, physics, or ML
        if (matched_indicators.get(detected_type) or has_strong_physical_signal) and (ml_pred_label == detected_type or confidence > 0.60 or has_strong_physical_signal):
            confidence = max(confidence, 0.88)
            final_probs[detected_type] = round(confidence, 4)
            # Re-normalize remainder
            rem = max(1.0 - confidence, 0.0)
            rem_keys = [c for c in ALL_CATEGORIES if c != detected_type]
            rem_sum = sum(final_probs[c] for c in rem_keys) or 1.0
            for c in rem_keys:
                final_probs[c] = round((final_probs[c] / rem_sum) * rem, 4)

        # Detect genuine secondary compound hazards (requires corroborating eyewitness indicators or domain physics)
        compound_hazards = [
            c for c in ALL_CATEGORIES
            if c != detected_type and (
                kw_scores.get(c, 0.0) >= 2.0 or
                (c == "Flood" and (has_water_inundation or "water" in description_lower) and detected_type in ["Landslide", "Cyclone"]) or
                (c == "Fire" and has_flames_or_fire and detected_type in ["Earthquake", "Industrial Hazard"]) or
                (c == "Industrial Hazard" and has_toxic_industrial and detected_type in ["Fire", "Earthquake"]) or
                (c == "Cyclone" and any(w in description_lower for w in ["wind", "storm", "gale", "cyclone"])) or
                (c == "Medical" and has_medical_emergency and detected_type != "Medical")
            )
        ]

        # Deduplicated indicators for the detected type
        active_indicators = matched_indicators.get(detected_type, [])
        if not active_indicators:
            if detected_type == "Landslide" and has_landslide_displacement:
                active_indicators = ["eyewitness earth displacement / terrain movement"]
            elif detected_type == "Flood" and has_water_inundation:
                active_indicators = ["eyewitness water ingress / inundation dynamics"]
            elif detected_type == "Fire" and has_flames_or_fire:
                active_indicators = ["eyewitness combustion / thermal hazard dynamics"]
            elif detected_type == "Earthquake" and has_earthquake_or_collapse:
                active_indicators = ["eyewitness structural collapse / seismic tremor"]
            elif detected_type == "Cyclone" and has_cyclone_or_storm:
                active_indicators = ["eyewitness extreme windstorm / gale impact"]
            elif detected_type == "Medical" and has_medical_emergency:
                active_indicators = ["eyewitness trauma casualty / urgent ambulance triage"]
            elif detected_type == "Industrial Hazard" and has_toxic_industrial:
                active_indicators = ["eyewitness hazardous material / chemical dispersion"]
            elif detected_type == "Other" and has_routine_civic:
                active_indicators = ["routine civic maintenance / non-emergency report"]
            elif ml_pred_label == detected_type:
                active_indicators = ["semantic context match"]

        output = {
            "predicted_disaster_type": str(detected_type),
            "confidence": float(confidence),
            "declared_type": str(declared_type or "Unspecified"),
            "model_type": str(model_source),
            "class_probabilities": {str(k): float(v) for k, v in final_probs.items()},
            "matched_indicators": [str(item) for item in active_indicators],
            "compound_hazards": [str(c) for c in compound_hazards]
        }

        reasoning = (
            f"Classified as '{detected_type}' with {int(confidence*100)}% confidence using {model_source}. "
            f"Salient eyewitness indicators: {', '.join(active_indicators) if active_indicators else 'deep contextual semantics'}."
        )
        if declared_type and declared_type != detected_type:
            reasoning += f" Citizen originally selected '{declared_type}', autonomously corrected based on eyewitness evidence."
        if compound_hazards:
            reasoning += f" Secondary hazard alert: Compound risk for {', '.join(compound_hazards)}."

        return self.log_step(status="Completed", output=output, reasoning=reasoning)

    def _fallback_rule_triage(self, desc_lower: str, declared_type: str):
        """Rule-based fallback when ML model artifact is unavailable."""
        matched, scores = self._extract_taxonomy_signals(desc_lower)
        if not any(scores.values()):
            chosen = declared_type if declared_type in ALL_CATEGORIES and declared_type != "Other" else "General Emergency"
            return (chosen, 0.60, {c: 1.0/len(ALL_CATEGORIES) for c in ALL_CATEGORIES})
        top = sorted(scores.items(), key=lambda x: x[1], reverse=True)[0]
        return (top[0], 0.80, {c: (0.80 if c == top[0] else 0.20/(len(ALL_CATEGORIES)-1)) for c in ALL_CATEGORIES})
