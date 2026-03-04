
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, pipeline
import torch
#import nominatim # getting an address
import overpy
from geopy.geocoders import Nominatim # OpenStreetMap API
import requests
import peft
import json
import re 



def _parse_decision_json(decision_text: str) -> dict:
    match = re.search(r"\{[\s\S]*\}", decision_text)
    if not match:
        return {
            "use_tool": False,
            "location": None,
            "amenity": None,
            "confidence": 0.0,
            "reason": "No JSON found in router output"
        }

    try:
        data = json.loads(match.group(0))
    except Exception:
        return {
            "use_tool": False,
            "location": None,
            "amenity": None,
            "confidence": 0.0,
            "reason": "Invalid JSON in router output"
        }

    use_tool = bool(data.get("use_tool", False))
    location = data.get("location") if isinstance(data.get("location"), str) else None
    amenity = data.get("amenity") if isinstance(data.get("amenity"), str) else None
    confidence = data.get("confidence", 0.0)

    try:
        confidence = float(confidence)
    except Exception:
        confidence = 0.0

    confidence = max(0.0, min(1.0, confidence))

    if location:
        location = location.strip()
    if amenity:
        amenity = amenity.strip().lower()

    return {
        "use_tool": use_tool,
        "location": location,
        "amenity": amenity,
        "confidence": confidence,
        "reason": str(data.get("reason", ""))
    }


if decision["use_tool"] and decision["location"]:
        try:
            api_result = overpassSearch(
                address=decision["location"],
                distance=1000,
                amenity=decision["amenity"] or "restaurant"
            )
            messages.append(
                {
                    "role": "system",
                    "content": (
                        "Tool result (Overpass): "
                        f"{json.dumps(api_result)}. "
                        "Use this data to answer the user clearly and concisely."
                    )
                }
            )
        except Exception as e:
            messages.append(
                {
                    "role": "system",
                    "content": (
                        "Tool call failed with error: "
                        f"{str(e)}. Continue without tool output and acknowledge limits if needed."
                    )
                }
            )