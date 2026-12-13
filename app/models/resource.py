from datetime import datetime
from sqlalchemy import Column, Integer, String, Float, Text, DateTime
from app.database import Base

class RescueResource(Base):
    __tablename__ = "rescue_resources"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(100), nullable=False)
    resource_type = Column(String(50), nullable=False) # Ambulance, Fire Engine, Rescue Boat, NDRF Squad, Medical Team
    latitude = Column(Float, nullable=False)
    longitude = Column(Float, nullable=False)
    base_station = Column(String(100), nullable=False)
    status = Column(String(20), nullable=False, default="Available") # Available, Dispatched, On-Scene, Returning, Maintenance
    capacity = Column(Integer, default=4)
    contact_phone = Column(String(20), default="+91-112")
    current_incident_id = Column(Integer, nullable=True)
    compatible_disaster_types = Column(String(255), nullable=True)
    
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)


class HazardZone(Base):
    __tablename__ = "hazard_zones"

    id = Column(Integer, primary_key=True, index=True)
    name = Column(String(100), nullable=False)
    hazard_type = Column(String(50), nullable=False) # Flood Inundation, Landslide Blockage, Active Fire Zone, Road Cave-in
    latitude = Column(Float, nullable=False)
    longitude = Column(Float, nullable=False)
    radius_meters = Column(Float, default=500.0)
    risk_level = Column(String(20), default="High")
    description = Column(Text, nullable=True)
    is_active = Column(Integer, default=1)

    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
