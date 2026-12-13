from abc import ABC, abstractmethod
from typing import Dict, Any
from datetime import datetime

class BaseAgent(ABC):
    """
    Abstract Base Class for CrisisMind AI specialized agents.
    Provides uniform execution contract and structured traceability logging.
    """
    def __init__(self, name: str, role: str):
        self.name = name
        self.role = role

    @abstractmethod
    def run(self, context: Dict[str, Any]) -> Dict[str, Any]:
        """Executes agent-specific decision-making logic."""
        pass

    def log_step(self, status: str, output: Dict[str, Any], reasoning: str) -> Dict[str, Any]:
        """Formats structured agent output log for dashboard transparency."""
        return {
            "agent_name": self.name,
            "role": self.role,
            "status": status,
            "timestamp": datetime.utcnow().isoformat(),
            "output": output,
            "reasoning": reasoning
        }
