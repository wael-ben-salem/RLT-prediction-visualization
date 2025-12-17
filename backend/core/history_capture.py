import json
from typing import List, Dict, Any
from datetime import datetime

class HistoryCollector:
    """Collecte les événements pendant l'entraînement pour l'animation"""
    
    def __init__(self):
        self.events = []
        self.start_time = datetime.now()
    
    def add_event(self, event: Dict[str, Any], at_beginning=False):
        """Ajoute un événement à l'historique"""
        event_with_time = {
            **event,
            "timestamp": datetime.now().isoformat(),
            "elapsed_seconds": (datetime.now() - self.start_time).total_seconds()
        }
        
        if at_beginning:
            self.events.insert(0, event_with_time)
        else:
            self.events.append(event_with_time)
    
    def extend(self, events: List[Dict[str, Any]]):
        """Étend l'historique avec une liste d'événements"""
        self.events.extend(events)
    
    def get_history(self) -> List[Dict[str, Any]]:
        """Retourne l'historique complet"""
        return self.events
    
    def get_summary(self) -> Dict[str, Any]:
        """Retourne un résumé des événements"""
        event_types = {}
        for event in self.events:
            event_type = event.get("type", "UNKNOWN")
            event_types[event_type] = event_types.get(event_type, 0) + 1
        
        return {
            "total_events": len(self.events),
            "event_types": event_types,
            "duration_seconds": (datetime.now() - self.start_time).total_seconds(),
            "start_time": self.start_time.isoformat(),
            "end_time": datetime.now().isoformat()
        }
    
    def save_to_file(self, filepath: str):
        """Sauvegarde l'historique dans un fichier JSON"""
        history_data = {
            "events": self.events,
            "summary": self.get_summary()
        }
        
        with open(filepath, 'w') as f:
            json.dump(history_data, f, indent=2, default=str)
    
    def load_from_file(self, filepath: str):
        """Charge l'historique depuis un fichier JSON"""
        with open(filepath, 'r') as f:
            data = json.load(f)
            self.events = data.get("events", [])