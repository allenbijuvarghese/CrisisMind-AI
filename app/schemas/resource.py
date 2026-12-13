from datetime import datetime
from typing import Optional
from pydantic import BaseModel, Field

class ResourceBase(BaseModel):
    name: str
    resource_type: str # Ambulance, Fire Engine, Rescue Boat, NDRF Squad, Medical Team
    latitude: float
    longitude: float
    base_station: str
    status: str = "Available"
    capacity: int = 4
    contact_phone: str = "+91-112"
    compatible_disaster_types: Optional[str] = None

class ResourceCreate(ResourceBase):
    pass

class ResourceStatusUpdate(BaseModel):
    status: str
    current_incident_id: Optional[int] = None

class ResourceResponse(ResourceBase):
    id: int
    current_incident_id: Optional[int] = None
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True

class HazardZoneBase(BaseModel):
    name: str
    hazard_type: str
    latitude: float
    longitude: float
    radius_meters: float = 500.0
    risk_level: str = "High"
    description: Optional[str] = None
    is_active: int = 1

class HazardZoneResponse(HazardZoneBase):
    id: int
    created_at: datetime

    class Config:
        from_attributes = True
