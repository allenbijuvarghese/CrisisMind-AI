from datetime import datetime
from typing import Optional, Dict, Any, List
from pydantic import BaseModel, Field

class ReportBase(BaseModel):
    description: str = Field(..., description="Details and eyewitness description of the incident")
    disaster_type: str = Field("Other", description="Type of disaster (Flood, Fire, Landslide, Earthquake, Cyclone, etc.)")
    latitude: float = Field(..., description="GPS Latitude")
    longitude: float = Field(..., description="GPS Longitude")
    image_url: Optional[str] = None
    incident_id: Optional[str] = Field(None, description="Formatted tracking ID (e.g. INC00042)")

class ReportCreate(ReportBase):
    pass

class ReportStatusUpdate(BaseModel):
    status: str = Field(..., description="Status: Pending, Verified, Dispatched, Resolved, Rejected")
    assigned_resource_id: Optional[int] = None
    notes: Optional[str] = None

class AgentStepLog(BaseModel):
    agent_name: str
    status: str
    output: Dict[str, Any]
    reasoning: str
    timestamp: str

class ReportResponse(ReportBase):
    id: int
    incident_id: Optional[str] = None
    severity: str
    priority: str
    status: str
    analysis_notes: Optional[str] = None
    duplicate_of_id: Optional[int] = None
    is_fake: bool = False
    verification_score: float = 1.0
    assigned_resource_id: Optional[int] = None
    agent_logs: Optional[str] = None
    route_info: Optional[str] = None
    created_at: datetime
    updated_at: datetime

    class Config:
        from_attributes = True
