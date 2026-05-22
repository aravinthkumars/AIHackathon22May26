# ============================================================
# weather_mcp_tool.py
# PURPOSE: Provides MCP-style live weather tool access for
#          the logistics agent pipeline.
#
# WHY MCP-STYLE TOOLING:
#   Weather changes continuously, so it should not rely only
#   on static vector documents. This file acts like a Model
#   Context Protocol tool adapter: agents call a structured
#   tool function and receive live/current weather observations.
#
# DESIGN FOR HACKATHON:
#   1. Uses a deterministic city-weather simulator by default
#      so the demo works without any third-party API key.
#   2. If WEATHER_API_URL is configured in .env, the same tool
#      can call an external weather endpoint.
#   3. Returns structured JSON-like dicts that downstream agents
#      can use for risk, drone feasibility, and compliance checks.
# ============================================================

import os
import random
import requests
from dotenv import load_dotenv

# Load .env from backend/.env
env_path = os.path.join(os.path.dirname(__file__), "..", ".env")
load_dotenv(env_path)

WEATHER_API_URL = os.getenv("WEATHER_API_URL", "").strip()
WEATHER_API_KEY = os.getenv("WEATHER_API_KEY", "").strip()


# ============================================================
# CITY WEATHER PROFILES
# These simulate current observations for major Indian logistics
# hubs. Values are realistic enough for a technical demo.
# ============================================================

CITY_WEATHER_PROFILES = {
    "mumbai":      {"condition": "Heavy Monsoon Rain", "temperature_c": 29, "wind_kmph": 38, "visibility_m": 900,  "rainfall_mm_hr": 8.0, "alert": "ORANGE"},
    "pune":        {"condition": "Moderate Rain",       "temperature_c": 27, "wind_kmph": 26, "visibility_m": 1600, "rainfall_mm_hr": 3.5, "alert": "YELLOW"},
    "delhi":       {"condition": "Dense Fog",           "temperature_c": 14, "wind_kmph": 10, "visibility_m": 250,  "rainfall_mm_hr": 0.0, "alert": "ORANGE"},
    "gurgaon":     {"condition": "Fog and Smog",        "temperature_c": 16, "wind_kmph": 12, "visibility_m": 450,  "rainfall_mm_hr": 0.0, "alert": "YELLOW"},
    "bangalore":   {"condition": "Cloudy",              "temperature_c": 24, "wind_kmph": 18, "visibility_m": 3500, "rainfall_mm_hr": 0.8, "alert": "GREEN"},
    "bengaluru":   {"condition": "Cloudy",              "temperature_c": 24, "wind_kmph": 18, "visibility_m": 3500, "rainfall_mm_hr": 0.8, "alert": "GREEN"},
    "chennai":     {"condition": "Humid with Rain",     "temperature_c": 31, "wind_kmph": 30, "visibility_m": 1400, "rainfall_mm_hr": 4.0, "alert": "YELLOW"},
    "hyderabad":   {"condition": "Clear",               "temperature_c": 30, "wind_kmph": 16, "visibility_m": 5000, "rainfall_mm_hr": 0.0, "alert": "GREEN"},
    "kolkata":     {"condition": "Cyclone Watch",       "temperature_c": 28, "wind_kmph": 45, "visibility_m": 700,  "rainfall_mm_hr": 12.0,"alert": "RED"},
    "jaipur":      {"condition": "Hot and Dry",         "temperature_c": 43, "wind_kmph": 22, "visibility_m": 4000, "rainfall_mm_hr": 0.0, "alert": "YELLOW"},
    "ahmedabad":   {"condition": "Extreme Heat",        "temperature_c": 46, "wind_kmph": 20, "visibility_m": 3800, "rainfall_mm_hr": 0.0, "alert": "ORANGE"},
    "guwahati":    {"condition": "Heavy Rain",          "temperature_c": 26, "wind_kmph": 32, "visibility_m": 800,  "rainfall_mm_hr": 10.0,"alert": "ORANGE"},
}

DEFAULT_WEATHER = {"condition": "Partly Cloudy", "temperature_c": 30, "wind_kmph": 18, "visibility_m": 4000, "rainfall_mm_hr": 0.0, "alert": "GREEN"}


# ============================================================
# Helpers
# ============================================================

def normalize_city_name(city: str) -> str:
    """Converts route/city strings into lookup-friendly keys."""
    if not city:
        return "unknown"
    cleaned = city.lower().replace("-", " ").replace("_", " ").strip()
    return cleaned.split()[0] if cleaned else "unknown"


def score_weather_risk(weather: dict) -> tuple[int, list]:
    """Converts raw weather values into a 0-100 operational risk score."""
    score = 0
    signals = []

    condition = weather.get("condition", "").lower()
    wind = float(weather.get("wind_kmph", 0))
    visibility = float(weather.get("visibility_m", 9999))
    rainfall = float(weather.get("rainfall_mm_hr", 0))
    temp = float(weather.get("temperature_c", 25))
    alert = weather.get("alert", "GREEN").upper()

    if "cyclone" in condition:
        score += 45
        signals.append("Cyclone watch/current cyclone condition detected")
    if "fog" in condition or visibility < 500:
        score += 25
        signals.append(f"Low visibility: {visibility} m")
    if wind > 40:
        score += 30
        signals.append(f"Wind above drone threshold: {wind} km/h")
    elif wind > 30:
        score += 15
        signals.append(f"Elevated wind: {wind} km/h")
    if rainfall > 5:
        score += 25
        signals.append(f"Rainfall above drone threshold: {rainfall} mm/hr")
    elif rainfall > 2:
        score += 10
        signals.append(f"Moderate rainfall: {rainfall} mm/hr")
    if temp > 45 or temp < 0:
        score += 20
        signals.append(f"Temperature outside safe drone range: {temp}°C")
    elif temp > 42:
        score += 10
        signals.append(f"High temperature may degrade drone battery: {temp}°C")
    if alert == "RED":
        score += 30
        signals.append("Official weather alert: RED")
    elif alert == "ORANGE":
        score += 15
        signals.append("Official weather alert: ORANGE")

    return min(score, 100), signals


def call_external_weather_api(city: str) -> dict | None:
    """Optional external weather API adapter, activated by .env config."""
    if not WEATHER_API_URL:
        return None

    try:
        params = {"city": city}
        headers = {}
        if WEATHER_API_KEY:
            headers["Authorization"] = f"Bearer {WEATHER_API_KEY}"

        response = requests.get(WEATHER_API_URL, params=params, headers=headers, timeout=6)
        response.raise_for_status()
        data = response.json()

        return {
            "city": city,
            "condition": data.get("condition", data.get("weather", "Unknown")),
            "temperature_c": data.get("temperature_c", data.get("temp_c", 30)),
            "wind_kmph": data.get("wind_kmph", data.get("wind", 0)),
            "visibility_m": data.get("visibility_m", data.get("visibility", 4000)),
            "rainfall_mm_hr": data.get("rainfall_mm_hr", data.get("rain", 0)),
            "alert": data.get("alert", "GREEN"),
            "source": "External Weather MCP API"
        }
    except Exception as exc:
        print(f"   ⚠️ Weather MCP external API failed for {city}: {exc}")
        return None


# ============================================================
# Main MCP-style tool function
# ============================================================

def get_live_weather_for_route(origin: str, destination: str) -> dict:
    """
    MCP-style tool function used by WeatherTrafficAgent.
    Returns current weather for origin, destination, and route risk.
    """
    origin_key = normalize_city_name(origin)
    destination_key = normalize_city_name(destination)

    live_points = []
    for role, city_key, city_raw in [
        ("origin", origin_key, origin),
        ("destination", destination_key, destination),
    ]:
        external = call_external_weather_api(city_raw or city_key)
        if external:
            weather = external
        else:
            base = CITY_WEATHER_PROFILES.get(city_key, DEFAULT_WEATHER).copy()
            jitter = random.Random(city_key).choice([-1, 0, 1])
            weather = {**base, "city": city_raw or city_key.title(), "source": "Weather MCP Simulator", "temperature_c": base["temperature_c"] + jitter}

        risk_score, signals = score_weather_risk(weather)
        live_points.append({**weather, "role": role, "weather_risk_score": risk_score, "risk_signals": signals})

    route_risk_score = max(point["weather_risk_score"] for point in live_points)
    route_alert = "RED" if route_risk_score >= 70 else "ORANGE" if route_risk_score >= 45 else "YELLOW" if route_risk_score >= 20 else "GREEN"

    return {
        "source": "Weather MCP",
        "origin": live_points[0],
        "destination": live_points[1],
        "route_weather_risk_score": route_risk_score,
        "route_weather_alert": route_alert,
        "summary": build_live_weather_summary(live_points, route_risk_score, route_alert)
    }


def build_live_weather_summary(live_points: list, route_risk_score: int, route_alert: str) -> str:
    """Formats live weather output for LLM/RAG context injection."""
    lines = ["LIVE WEATHER MCP OBSERVATIONS:"]
    lines.append(f"Route Weather Alert: {route_alert} | MCP Risk Score: {route_risk_score}/100")

    for point in live_points:
        lines.append(
            f"- {point['role'].upper()} {point.get('city', 'Unknown')}: "
            f"{point.get('condition')} | Temp {point.get('temperature_c')}°C | "
            f"Wind {point.get('wind_kmph')} km/h | Visibility {point.get('visibility_m')} m | "
            f"Rain {point.get('rainfall_mm_hr')} mm/hr | Alert {point.get('alert')} | "
            f"Source: {point.get('source')}"
        )
        if point.get("risk_signals"):
            lines.append(f"  Risk Signals: {', '.join(point['risk_signals'])}")

    return "\n".join(lines)
