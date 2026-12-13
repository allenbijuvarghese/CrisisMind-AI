from sqlalchemy.orm import Session
from app.models.resource import RescueResource, HazardZone
from app.models.report import EmergencyReport

KERALA_RESCUE_FLEET = [
    {
        "name": "Coastal Operations Rescue Boat Flotilla",
        "resource_type": "Rescue Boat",
        "latitude": 9.9800,
        "longitude": 76.2300,
        "base_station": "Coastal Operations Depot",
        "status": "Available",
        "capacity": 10,
        "contact_phone": "+91-9447000101"
    },
    {
        "name": "Naval Flood Relief & Diving Squad",
        "resource_type": "Rescue Boat",
        "latitude": 9.9400,
        "longitude": 76.2650,
        "base_station": "Naval Command Rescue Base",
        "status": "Available",
        "capacity": 8,
        "contact_phone": "+91-9447000102"
    },
    {
        "name": "Rapid Response Fire & Rescue Tender #07",
        "resource_type": "Fire Engine",
        "latitude": 9.9950,
        "longitude": 76.2950,
        "base_station": "Central Fire Station Hub",
        "status": "Available",
        "capacity": 5,
        "contact_phone": "+91-9447000103"
    },
    {
        "name": "High-Pressure Flood & Fire Rescue Tender",
        "resource_type": "Fire Engine",
        "latitude": 10.1150,
        "longitude": 76.3500,
        "base_station": "River Corridor Fire Station",
        "status": "Available",
        "capacity": 6,
        "contact_phone": "+91-9447000104"
    },
    {
        "name": "Advanced Trauma Care Ambulance #14",
        "resource_type": "Ambulance",
        "latitude": 9.9850,
        "longitude": 76.2800,
        "base_station": "General Hospital Trauma Center",
        "status": "Available",
        "capacity": 3,
        "contact_phone": "+91-108"
    },
    {
        "name": "Medical College Critical Care Unit",
        "resource_type": "Ambulance",
        "latitude": 10.0500,
        "longitude": 76.3550,
        "base_station": "Govt Medical College Trauma Post",
        "status": "Available",
        "capacity": 3,
        "contact_phone": "+91-9447000106"
    },
    {
        "name": "Specialized Urban Search & Rescue (USAR) Squad",
        "resource_type": "NDRF Squad",
        "latitude": 11.6850,
        "longitude": 76.1300,
        "base_station": "Disaster Response Base",
        "status": "Available",
        "capacity": 20,
        "contact_phone": "+91-9447000107"
    },
    {
        "name": "State Mountain Disaster Response Battalion",
        "resource_type": "NDRF Squad",
        "latitude": 10.5250,
        "longitude": 76.2150,
        "base_station": "Police Disaster Operations Battalion",
        "status": "Available",
        "capacity": 15,
        "contact_phone": "+91-9447000108"
    },
    {
        "name": "High-Range Mountain Rescue Squad",
        "resource_type": "NDRF Squad",
        "latitude": 10.0880,
        "longitude": 77.0600,
        "base_station": "Mountain Emergency Rescue Post",
        "status": "Available",
        "capacity": 12,
        "contact_phone": "+91-9447000109"
    }
]

KERALA_HAZARD_ZONES = [
    {
        "name": "Hill Slope Landslide & Debris Corridor",
        "hazard_type": "Landslide Blockage",
        "latitude": 11.5300,
        "longitude": 76.1800,
        "radius_meters": 1200.0,
        "risk_level": "Critical",
        "description": "Active hill slope collapse and mud torrent corridor. Access obstructed; bypass route enforced."
    },
    {
        "name": "River Basin Lowland Flood Inundation Zone",
        "hazard_type": "Flood Inundation",
        "latitude": 10.1100,
        "longitude": 76.3500,
        "radius_meters": 950.0,
        "risk_level": "Critical",
        "description": "River surge overflowing by 4.5m. Arterial road sectors fully submerged; watercraft navigation only."
    },
    {
        "name": "Wetland Delta Waterlogging Corridor",
        "hazard_type": "Flood Inundation",
        "latitude": 9.4950,
        "longitude": 76.4000,
        "radius_meters": 1500.0,
        "risk_level": "High",
        "description": "Water level 1.5m above ground level. Road transport blocked; only country rescue boats navigable."
    },
    {
        "name": "High-Altitude Mountain Highway Hazard Zone",
        "hazard_type": "Landslide Blockage",
        "latitude": 10.1700,
        "longitude": 77.0200,
        "radius_meters": 800.0,
        "risk_level": "High",
        "description": "Massive rockfall on hillside slope; highway corridor partially blocked by heavy boulders."
    },
    {
        "name": "Coastal Swell Inundation Zone",
        "hazard_type": "Coastal Surge",
        "latitude": 9.8000,
        "longitude": 76.2800,
        "radius_meters": 700.0,
        "risk_level": "High",
        "description": "High tide swell waves breached sea barrier; saline inundation affecting coastal households."
    }
]

def seed_database_defaults(db: Session):
    """Seeds Kerala emergency resources and hazard zones with baseline fleet and full statewide datasets."""
    if db.query(RescueResource).count() == 0:
        for res_data in KERALA_RESCUE_FLEET:
            res = RescueResource(**res_data)
            db.add(res)
        db.commit()

    if db.query(HazardZone).count() == 0:
        for haz_data in KERALA_HAZARD_ZONES:
            haz = HazardZone(**haz_data)
            db.add(haz)
        db.commit()

    # Automatically enrich with statewide Kerala datasets (500 resources, 250 hazard zones) if data folder exists
    try:
        from app.services.dataset_importer import import_fleet_resources, import_hazard_zones
        import_fleet_resources(db)
        import_hazard_zones(db)
    except Exception as e:
        print(f"[Dataset Seeder]: Notice loading statewide CSVs: {e}")

def seed_statewide_dataset(db: Session, force: bool = False):
    """Force re-seeds the entire 500 emergency fleet and 250 hazard zones from data CSV files."""
    from app.services.dataset_importer import import_fleet_resources, import_hazard_zones
    res_count = import_fleet_resources(db, force=force)
    haz_count = import_hazard_zones(db, force=force)
    return {
        "status": "success",
        "resources_seeded": res_count,
        "hazard_zones_seeded": haz_count,
        "message": "Successfully ingested statewide Kerala disaster response datasets."
    }

