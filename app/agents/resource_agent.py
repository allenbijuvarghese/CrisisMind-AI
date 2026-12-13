import math
from typing import Dict, Any, List, Optional
from app.agents.base_agent import BaseAgent
from app.agents.verification_agent import haversine_km

PRIMARY_RESCUE_MAP = {
    "Fire": ["Fire Truck", "Fire Engine"],
    "Flood": ["Rescue Boat", "Search and Rescue Team", "NDRF Squad", "Rescue Team"],
    "Landslide": ["Heavy Equipment", "NDRF Squad", "Search and Rescue Team", "Rescue Team"],
    "Earthquake": ["Search and Rescue Team", "Heavy Equipment", "NDRF Squad", "Rescue Team"],
    "Cyclone": ["Rescue Boat", "Search and Rescue Team", "NDRF Squad", "Rescue Team", "Civil Defence"],
    "Medical": ["Ambulance", "Medical Team", "Hospital", "Medical Supplies"],
    "Medical Emergency": ["Ambulance", "Medical Team", "Hospital", "Medical Supplies"],
    "Road Accident": ["Ambulance", "Rescue Team", "Heavy Equipment"],
    "Industrial Hazard": ["Fire Truck", "Fire Engine", "NDRF Squad", "Rescue Team"],
    "Other": ["Rescue Team", "Search and Rescue Team", "NDRF Squad", "Civil Defence"]
}

SECONDARY_RESCUE_MAP = {
    "Fire": ["Water Tanker", "NDRF Squad", "Rescue Team", "Civil Defence"],
    "Flood": ["Civil Defence", "Water Tanker"],
    "Landslide": ["Civil Defence"],
    "Earthquake": ["Civil Defence", "Medical Supplies"],
    "Cyclone": ["Water Tanker", "Fire Truck"],
    "Medical": ["Civil Defence"],
    "Medical Emergency": ["Civil Defence"],
    "Road Accident": ["Fire Truck", "Civil Defence"],
    "Industrial Hazard": ["Water Tanker", "Civil Defence"],
    "Other": ["Ambulance", "Fire Truck", "Rescue Boat", "Water Tanker"]
}

# Legacy compatibility mapping for external callers
RESOURCE_CAPABILITY_MAP = {
    k: PRIMARY_RESCUE_MAP[k] + SECONDARY_RESCUE_MAP.get(k, [])
    for k in PRIMARY_RESCUE_MAP
}

class ResourceAllocationAgent(BaseAgent):
    """
    Resource Allocation Agent: Evaluates emergency resource inventory, enforces strict
    operational capability constraints and terrain disqualifications, optimizes distance and ETAs,
    and dispatches the correct primary rescue unit with verified backup options.
    """
    def __init__(self):
        super().__init__(name="Resource Allocation Agent", role="Emergency Fleet & Asset Dispatch Optimizer")

    def run(self, context: Dict[str, Any]) -> Dict[str, Any]:
        incident_lat = float(context.get("latitude", 0.0))
        incident_lon = float(context.get("longitude", 0.0))
        disaster_type = context.get("predicted_disaster_type", "Other")
        target_town = (context.get("district_or_town") or "").strip()
        available_resources = context.get("available_resources", [])

        desc_lower = (context.get("description") or "").lower()
        estimated_trapped = int(context.get("estimated_trapped") or 0)

        # Environmental and situational context signals
        has_trapped_or_buried = estimated_trapped > 0 or any(w in desc_lower for w in ["trapped", "buried", "under rubble", "under mud", "in danger", "crushed"])
        has_mountain_or_hill = any(w in desc_lower for w in ["mountain", "hill", "hills", "ghat", "slope", "rockfall", "boulder", "gravel", "stone slide", "debris", "sludge", "trail", "gap road"])
        has_water_inundation = any(w in desc_lower for w in ["flood", "water", "submerged", "river", "canal", "lake", "drowning", "boat", "inundat", "polder", "bund breach", "backwater"])
        has_fire = any(w in desc_lower for w in ["fire", "blaze", "flames", "smoke", "burning", "explosion", "godown", "warehouse fire"])
        has_chemical = any(w in desc_lower for w in ["ammonia", "gas leak", "chemical", "toxic", "fumes", "hazmat"])

        primary_types = PRIMARY_RESCUE_MAP.get(disaster_type, PRIMARY_RESCUE_MAP["Other"])
        secondary_types = SECONDARY_RESCUE_MAP.get(disaster_type, SECONDARY_RESCUE_MAP["Other"])

        scored_candidates: List[Dict[str, Any]] = []

        for res in available_resources:
            r_id = getattr(res, "id", None) or (res.get("id") or res.get("resource_id") if isinstance(res, dict) else None)
            r_name = getattr(res, "name", None) or (res.get("name") or res.get("resource_name") if isinstance(res, dict) else None)
            r_type = getattr(res, "resource_type", None) or (res.get("resource_type") if isinstance(res, dict) else None)
            r_lat = getattr(res, "latitude", None) or (res.get("latitude") if isinstance(res, dict) else None)
            r_lon = getattr(res, "longitude", None) or (res.get("longitude") if isinstance(res, dict) else None)
            r_station = getattr(res, "base_station", None) or (res.get("base_station") or res.get("district_or_town") if isinstance(res, dict) else None)
            r_status = getattr(res, "status", None) or (res.get("status") if isinstance(res, dict) else "Available")
            r_compat = getattr(res, "compatible_disaster_types", None) or (res.get("compatible_disaster_types") if isinstance(res, dict) else None)

            if r_lat is not None and r_lon is not None:
                dist_km = round(haversine_km(incident_lat, incident_lon, float(r_lat), float(r_lon)), 2)
                eta_minutes = max(round((dist_km / 40.0) * 60 + 2), 3)

                suitability_score = 0

                # 1. Primary vs Secondary capability tier matching
                if r_type in primary_types:
                    # Index in primary tier grants tier score
                    suitability_score += 180 - (primary_types.index(r_type) * 15)
                elif r_type in secondary_types:
                    suitability_score += 60 - (secondary_types.index(r_type) * 10)
                else:
                    suitability_score -= 200 # Unsuitable equipment for disaster

                # 2. Strict Physical & Operational Disqualifications
                # Never dispatch a Rescue Boat to a mountain, hill, landslide, or structural fire
                if r_type == "Rescue Boat" and (has_mountain_or_hill or has_fire or disaster_type in ["Landslide", "Fire", "Industrial Hazard"]):
                    suitability_score -= 10000

                # Never dispatch a Fire Truck to an open water flood or mountain rockfall (unless active fire)
                if r_type in ["Fire Truck", "Fire Engine"] and not has_fire and not has_chemical:
                    if disaster_type in ["Flood", "Landslide", "Medical"]:
                        suitability_score -= 10000

                # Never dispatch Heavy Equipment to a pure hospital medical emergency
                if r_type == "Heavy Equipment" and disaster_type in ["Medical", "Medical Emergency"]:
                    suitability_score -= 10000

                # Never dispatch an Ambulance as the sole primary unit to fight a fire or dig out a landslide
                if r_type == "Ambulance" and disaster_type in ["Fire", "Landslide", "Flood"]:
                    suitability_score -= 120

                # 3. Contextual physical enhancements
                if has_trapped_or_buried and r_type in ["Heavy Equipment", "NDRF Squad", "Search and Rescue Team", "Rescue Team"]:
                    suitability_score += 60

                if (has_mountain_or_hill or disaster_type == "Landslide") and r_type in ["Heavy Equipment", "NDRF Squad", "Rescue Team"]:
                    suitability_score += 80

                if (has_water_inundation or disaster_type == "Flood") and not has_mountain_or_hill and r_type in ["Rescue Boat", "NDRF Squad", "Rescue Team"]:
                    suitability_score += 80

                if (has_fire or disaster_type == "Fire") and r_type in ["Fire Truck", "Fire Engine"]:
                    suitability_score += 100

                # 4. Explicit compatibility metadata bonus
                if r_compat:
                    compat_tokens = [c.strip().lower() for c in r_compat.split(";")]
                    if disaster_type.lower() in compat_tokens:
                        suitability_score += 30

                # 5. Local district / town alignment bonus
                if target_town and r_station and target_town.lower() == r_station.lower():
                    suitability_score += 150

                # 6. Status penalty
                status_penalty = 500 if r_status != "Available" else 0

                # 7. Distance penalty with exponential damping for cross-district dispatches
                distance_cost = dist_km * 2.5
                if dist_km > 60.0:
                    distance_cost += (dist_km - 60.0) * 8.0

                # Final composite rank score (lower is better rank)
                dispatch_rank = distance_cost - suitability_score + status_penalty

                scored_candidates.append({
                    "id": r_id,
                    "name": r_name,
                    "resource_type": r_type,
                    "base_station": r_station,
                    "status": r_status,
                    "distance_km": dist_km,
                    "eta_minutes": eta_minutes,
                    "is_preferred_type": (r_type in primary_types),
                    "dispatch_rank": dispatch_rank,
                    "coordinates": {"lat": float(r_lat), "lon": float(r_lon)}
                })

        # Sort candidates
        scored_candidates.sort(key=lambda x: x["dispatch_rank"])

        recommended_unit: Optional[Dict[str, Any]] = scored_candidates[0] if scored_candidates else None
        backup_units: List[Dict[str, Any]] = scored_candidates[1:3] if len(scored_candidates) > 1 else []

        output = {
            "recommended_resource": recommended_unit,
            "backup_resources": backup_units,
            "candidates_evaluated": len(scored_candidates),
            "suitable_resource_types": primary_types
        }

        if recommended_unit:
            reasoning = (
                f"Selected '{recommended_unit['name']}' ({recommended_unit['resource_type']}) stationed at "
                f"'{recommended_unit['base_station']}'. Distance: {recommended_unit['distance_km']} km | "
                f"Projected ETA: {recommended_unit['eta_minutes']} minutes. Status: {recommended_unit['status']}."
            )
        else:
            reasoning = "No rescue resources currently available in the active registry."

        return self.log_step(status="Completed", output=output, reasoning=reasoning)
