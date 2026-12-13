import os
import csv
from typing import Dict, Any, List, Optional
from collections import defaultdict

from app.agents.resource_agent import ResourceAllocationAgent, RESOURCE_CAPABILITY_MAP
from app.agents.verification_agent import haversine_km
from app.services.dataset_importer import load_csv_records

class AllocationBenchmarkEvaluator:
    """
    Evaluates CrisisMind AI's autonomous ResourceAllocationAgent against
    the statewide allocation benchmark dataset (data/allocation_results.csv).
    """
    def __init__(self):
        self.agent = ResourceAllocationAgent()
        self._cached_resources = None
        self._cached_incidents = None

    def _get_resources(self) -> List[Dict[str, Any]]:
        if self._cached_resources is None:
            raw_res = load_csv_records("resources.csv")
            self._cached_resources = []
            for idx, r in enumerate(raw_res, 1):
                self._cached_resources.append({
                    "id": idx,
                    "resource_id": r.get("resource_id", f"RES{idx:04d}"),
                    "name": r.get("resource_name", f"Resource {idx}"),
                    "resource_type": r.get("resource_type", "Ambulance"),
                    "latitude": float(r.get("latitude", 0.0)),
                    "longitude": float(r.get("longitude", 0.0)),
                    "base_station": r.get("district_or_town", "Kerala"),
                    "status": "Available" if int(float(r.get("available_units", 1))) > 0 else "Dispatched",
                    "compatible_disaster_types": r.get("compatible_disaster_types", "")
                })
        return self._cached_resources

    def _get_incidents_map(self) -> Dict[str, Dict[str, Any]]:
        if self._cached_incidents is None:
            raw_inc = load_csv_records("incidents.csv")
            self._cached_incidents = {r["incident_id"]: r for r in raw_inc if "incident_id" in r}
        return self._cached_incidents

    def run_benchmark(self, sample_size: int = 100) -> Dict[str, Any]:
        """
        Runs comprehensive comparative benchmark against allocation_results.csv.
        """
        resources = self._get_resources()
        incidents = self._get_incidents_map()
        raw_results = load_csv_records("allocation_results.csv")

        if not raw_results or not resources or not incidents:
            return {
                "status": "error",
                "message": "Allocation benchmark datasets missing or incomplete in data/ directory."
            }

        sample_cases = raw_results[:sample_size] if sample_size > 0 else raw_results

        total_evaluated = 0
        exact_id_matches = 0
        type_matches = 0
        same_district_agent = 0
        same_district_dataset = 0

        agent_distances = []
        dataset_distances = []
        agent_etas = []

        by_disaster = defaultdict(lambda: {"count": 0, "agent_dist_sum": 0.0, "dataset_dist_sum": 0.0, "type_matched": 0})
        comparisons = []

        for row in sample_cases:
            inc_id = row.get("incident_id")
            inc = incidents.get(inc_id)
            if not inc:
                continue

            total_evaluated += 1
            dtype = inc.get("disaster_type", "Other")
            town = inc.get("district_or_town", "")
            lat = float(inc.get("latitude", 0.0))
            lon = float(inc.get("longitude", 0.0))

            dataset_dist = float(row.get("distance_km", 0.0))
            dataset_r_id = row.get("resource_id", "")
            dataset_r_type = row.get("resource_type", "")
            dataset_town = row.get("district_or_town", "")

            # Run Autonomous AI Resource Allocation Agent
            res_output = self.agent.run({
                "latitude": lat,
                "longitude": lon,
                "predicted_disaster_type": dtype,
                "district_or_town": town,
                "available_resources": resources
            })

            rec = res_output["output"]["recommended_resource"]
            if rec:
                agent_dist = rec.get("distance_km", 0.0)
                agent_eta = rec.get("eta_minutes", 10)
                agent_r_type = rec.get("resource_type", "")
                agent_r_id = rec.get("resource_id", "")
                agent_station = rec.get("base_station", "")

                agent_distances.append(agent_dist)
                dataset_distances.append(dataset_dist)
                agent_etas.append(agent_eta)

                if agent_r_id == dataset_r_id:
                    exact_id_matches += 1
                if agent_r_type == dataset_r_type:
                    type_matches += 1

                if town and agent_station and town.lower() == agent_station.lower():
                    same_district_agent += 1
                if town and dataset_town and town.lower() == dataset_town.lower():
                    same_district_dataset += 1

                by_disaster[dtype]["count"] += 1
                by_disaster[dtype]["agent_dist_sum"] += agent_dist
                by_disaster[dtype]["dataset_dist_sum"] += dataset_dist
                if agent_r_type == dataset_r_type:
                    by_disaster[dtype]["type_matched"] += 1

                if len(comparisons) < 10:
                    comparisons.append({
                        "incident_id": inc_id,
                        "disaster_type": dtype,
                        "severity": inc.get("severity", "Medium"),
                        "town": town,
                        "description": inc.get("description", "")[:65] + "...",
                        "dataset_resource": f"{row.get('resource_name', dataset_r_id)} ({dataset_r_type})",
                        "dataset_dist_km": dataset_dist,
                        "agent_resource": f"{rec.get('name')} ({agent_r_type})",
                        "agent_dist_km": agent_dist,
                        "agent_eta_mins": agent_eta,
                        "type_aligned": agent_r_type == dataset_r_type
                    })

        avg_agent_dist = round(sum(agent_distances) / max(len(agent_distances), 1), 2)
        avg_dataset_dist = round(sum(dataset_distances) / max(len(dataset_distances), 1), 2)
        avg_agent_eta = round(sum(agent_etas) / max(len(agent_etas), 1), 1)

        type_match_pct = round((type_matches / max(total_evaluated, 1)) * 100, 1)
        same_district_pct = round((same_district_agent / max(total_evaluated, 1)) * 100, 1)

        disaster_breakdown = {}
        for k, v in by_disaster.items():
            cnt = v["count"]
            disaster_breakdown[k] = {
                "incident_count": cnt,
                "avg_agent_distance_km": round(v["agent_dist_sum"] / max(cnt, 1), 2),
                "avg_dataset_distance_km": round(v["dataset_dist_sum"] / max(cnt, 1), 2),
                "type_match_pct": round((v["type_matched"] / max(cnt, 1)) * 100, 1)
            }

        return {
            "status": "success",
            "total_evaluated": total_evaluated,
            "fleet_size_evaluated": len(resources),
            "type_match_accuracy_pct": type_match_pct,
            "avg_agent_distance_km": avg_agent_dist,
            "avg_dataset_distance_km": avg_dataset_dist,
            "avg_agent_eta_minutes": avg_agent_eta,
            "same_district_dispatch_rate_pct": same_district_pct,
            "disaster_breakdown": disaster_breakdown,
            "sample_comparisons": comparisons
        }
