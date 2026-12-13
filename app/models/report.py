from datetime import datetime
from sqlalchemy import Column, Integer, String, Float, Text, DateTime, Boolean, ForeignKey
from app.database import Base

class EmergencyReport(Base):
    __tablename__ = "emergency_reports"

    id = Column(Integer, primary_key=True, index=True)
    incident_id = Column(String(30), unique=True, index=True, nullable=True) # Unique incident tracking code (e.g. INC00042)
    description = Column(Text, nullable=False)
    disaster_type = Column(String(50), nullable=False)
    latitude = Column(Float, nullable=False)
    longitude = Column(Float, nullable=False)
    severity = Column(String(20), nullable=False, default="Medium")
    priority = Column(String(20), nullable=False, default="P3 - Medium")
    status = Column(String(20), nullable=False, default="Pending") # Pending, Verified, Dispatched, Resolved, Rejected
    analysis_notes = Column(Text, nullable=True)
    
    # Enhanced Multi-Agent System Fields
    duplicate_of_id = Column(Integer, nullable=True)
    is_fake = Column(Boolean, default=False)
    verification_score = Column(Float, default=1.0) # 0.0 to 1.0
    assigned_resource_id = Column(Integer, nullable=True)
    agent_logs = Column(Text, nullable=True) # JSON representation of multi-agent execution
    route_info = Column(Text, nullable=True) # Waypoints, safe path, hazards
    image_url = Column(String(255), nullable=True)

    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)
