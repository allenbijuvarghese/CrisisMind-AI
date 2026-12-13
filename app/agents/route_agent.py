import math
from typing import Dict, Any, List
from app.agents.base_agent import BaseAgent
from app.agents.verification_agent import haversine_km

def point_to_segment_distance_m(lat1: float, lon1: float, lat2: float, lon2: float, plat: float, plon: float) -> float:
    """Calculates perpendicular shortest distance in meters from (plat, plon) to line segment (lat1, lon1)-(lat2, lon2)."""
    dx = lat2 - lat1
    dy = lon2 - lon1
    if dx == 0.0 and dy == 0.0:
        return haversine_km(lat1, lon1, plat, plon) * 1000.0
    t = ((plat - lat1) * dx + (plon - lon1) * dy) / (dx * dx + dy * dy)
    t = max(0.0, min(1.0, t))
    proj_lat = lat1 + t * dx
    proj_lon = lon1 + t * dy
    return haversine_km(proj_lat, proj_lon, plat, plon) * 1000.0

class RoutePlanningAgent(BaseAgent):
    """
    Route Planning Agent: Calculates safe and expeditious transit corridors between
    emergency deployment bases and disaster sites, actively steering around hazard zones,
    flooded underpasses, and road collapses using vector corridor intersection.
    """
    def __init__(self):
        super().__init__(name="Route Planning Agent", role="Safe Transit & Hazard Avoidance Navigator")

    def run(self, context: Dict[str, Any]) -> Dict[str, Any]:
        dest_lat = context.get("latitude", 0.0)
        dest_lon = context.get("longitude", 0.0)
        recommended_resource = context.get("recommended_resource")
        hazards = context.get("hazards", []) # List of HazardZone models or dicts

        if not recommended_resource or not recommended_resource.get("coordinates"):
            start_lat = dest_lat - 0.04
            start_lon = dest_lon - 0.04
            origin_name = "Central Emergency Base"
        else:
            coords = recommended_resource["coordinates"]
            start_lat = coords["lat"]
            start_lon = coords["lon"]
            origin_name = recommended_resource["base_station"]

        direct_dist_km = haversine_km(start_lat, start_lon, dest_lat, dest_lon)

        # Check for hazard intersections along the corridor
        active_threats: List[Dict[str, Any]] = []
        detour_needed = False

        for hz in hazards:
            h_lat = getattr(hz, "latitude", None) or hz.get("latitude")
            h_lon = getattr(hz, "longitude", None) or hz.get("longitude")
            h_name = getattr(hz, "name", None) or hz.get("name")
            h_type = getattr(hz, "hazard_type", None) or hz.get("hazard_type")
            h_rad = getattr(hz, "radius_meters", None) or hz.get("radius_meters", 500.0)

            if h_lat and h_lon:
                dist_to_hazard = point_to_segment_distance_m(start_lat, start_lon, dest_lat, dest_lon, h_lat, h_lon)

                if dist_to_hazard <= (h_rad + 200.0):
                    active_threats.append({
                        "hazard_name": h_name,
                        "hazard_type": h_type,
                        "hazard_lat": h_lat,
                        "hazard_lon": h_lon,
                        "distance_to_corridor_m": round(dist_to_hazard),
                        "radius_m": h_rad
                    })
                    detour_needed = True

        # Generate route waypoints for Leaflet map polyline
        waypoints: List[List[float]] = [[round(start_lat, 5), round(start_lon, 5)]]

        if detour_needed:
            # Find closest hazard threat to corridor to steer away perpendicularly
            primary_hazard = min(active_threats, key=lambda x: x["distance_to_corridor_m"])
            h_lat = primary_hazard["hazard_lat"]
            h_lon = primary_hazard["hazard_lon"]

            mid_lat = (start_lat + dest_lat) / 2.0
            mid_lon = (start_lon + dest_lon) / 2.0

            dx = dest_lat - start_lat
            dy = dest_lon - start_lon
            norm = math.sqrt(dx * dx + dy * dy) or 1.0
            perp_lat = -dy / norm
            perp_lon = dx / norm

            vec_h_lat = h_lat - mid_lat
            vec_h_lon = h_lon - mid_lon
            dot = perp_lat * vec_h_lat + perp_lon * vec_h_lon
            sign = -1.0 if dot > 0 else 1.0

            offset_deg = 0.015 * sign
            detour_offset_lat = mid_lat + perp_lat * offset_deg
            detour_offset_lon = mid_lon + perp_lon * offset_deg

            waypoints.append([round(detour_offset_lat, 5), round(detour_offset_lon, 5)])
            total_dist_km = round(direct_dist_km * 1.25, 2)
            route_status = "Safe Detour Active"
            advisory = (
                f"Direct route obstructed by {len(active_threats)} hazard zone(s): "
                f"{', '.join([t['hazard_name'] for t in active_threats[:3]])}. "
                f"Generated safe bypass detour avoiding high-risk sectors."
            )
        else:
            mid_lat = (start_lat + dest_lat) / 2.0
            mid_lon = (start_lon + dest_lon) / 2.0
            waypoints.append([round(mid_lat, 5), round(mid_lon, 5)])
            total_dist_km = round(direct_dist_km, 2)
            route_status = "Optimal Direct Corridor"
            advisory = "Clear transit corridor confirmed; no active roadblocks or hazardous zones detected."

        waypoints.append([round(dest_lat, 5), round(dest_lon, 5)])
        travel_time_min = max(round((total_dist_km / 42.0) * 60 + 2), 3)

        output = {
            "origin": origin_name,
            "origin_coords": [start_lat, start_lon],
            "destination_coords": [dest_lat, dest_lon],
            "route_status": route_status,
            "distance_km": total_dist_km,
            "eta_minutes": travel_time_min,
            "waypoints": waypoints,
            "hazards_avoided": active_threats,
            "advisory_notes": advisory
        }

        reasoning = (
            f"Navigation plan established from '{origin_name}' to incident site ({total_dist_km} km, "
            f"ETA {travel_time_min} mins). {advisory}"
        )

        return self.log_step(status="Completed", output=output, reasoning=reasoning)
