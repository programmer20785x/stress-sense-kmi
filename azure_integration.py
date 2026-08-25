"""
Azure IoT Integration
Fetches real wearable readings from Audrey's FastAPI endpoint.
Field names confirmed against Temmy's actual payload structure.
Falls back to simulated data if the API call fails or no data exists yet.
"""

import os
import requests

# --- CONFIG ---
AZURE_API_BASE_URL = os.environ.get(
    "AZURE_API_BASE_URL",
    "https://sagexp-api-bvathhbbdte9hdar.uksouth-01.azurewebsites.net"
)
AZURE_API_KEY = os.environ.get("AZURE_API_KEY", "")
DEVICE_ID = os.environ.get("DEVICE_ID", "")
USER_ID = os.environ.get("USER_ID", "")


def get_simulated_reading():
    """Fallback simulated data - used if real data is not available yet."""
    return {
        "stress_prediction": "stressed",
        "confidence": 87,
        "sensors": [
            {"name": "Skin Conductivity (SCL)", "contribution": 45, "deviation": "+2.3 SD above baseline"},
            {"name": "Heart Rate (HR)", "contribution": 30, "deviation": "+12 BPM above baseline"},
            {"name": "Skin Conductance Response (SCR)", "contribution": 15, "deviation": "Elevated event count"},
            {"name": "Accelerometer", "contribution": 10, "deviation": "Within normal range"},
        ],
        "source": "simulated"
    }


def parse_azure_response(data):
    """
    Convert Temmy's payload into the format our frontend expects.

    Temmy sends:
    {
        "device_id": "...",
        "user_id": "...",
        "timestamp": 1234567890,
        "classification": "stress" or "baseline",
        "confidence": 0.87,
        "features": {
            "hr_mean": ...,
            "scl_mean": ...,
            "scr_count": ...,
            "temp_mean": ...,
            "acc_mean": ...
        }
    }
    """
    try:
        classification = data.get("classification", "unknown")
        confidence = data.get("confidence", 0)
        features = data.get("features", {})

        # Map classification to display label
        if classification == "stress":
            prediction = "stressed"
        elif classification == "baseline":
            prediction = "baseline"
        else:
            prediction = classification

        # Convert confidence to percentage
        confidence_pct = int(confidence * 100) if confidence <= 1 else int(confidence)

        # Map Temmy's features to sensor display cards
        # Estimate relative contributions based on feature magnitudes
        # These weightings are approximate until Temmy provides feature importances
        sensors = []

        if "scl_mean" in features:
            sensors.append({
                "name": "Skin Conductance Level (SCL)",
                "contribution": 40,
                "deviation": f"Mean: {features['scl_mean']:.3f}"
            })

        if "hr_mean" in features:
            sensors.append({
                "name": "Heart Rate (HR)",
                "contribution": 30,
                "deviation": f"Mean: {features['hr_mean']:.1f} BPM"
            })

        if "scr_count" in features:
            sensors.append({
                "name": "Skin Conductance Responses (SCR)",
                "contribution": 20,
                "deviation": f"Count: {int(features['scr_count'])}"
            })

        if "acc_mean" in features:
            sensors.append({
                "name": "Accelerometer",
                "contribution": 10,
                "deviation": f"Mean: {features['acc_mean']:.3f}"
            })

        return {
            "stress_prediction": prediction,
            "confidence": confidence_pct,
            "sensors": sensors,
            "source": "live"
        }

    except Exception as e:
        print(f"Error parsing Azure response: {e}")
        return None


def get_live_reading(device_id=None, user_id=None):
    """
    Fetch the latest reading from Azure IoT via Audrey's FastAPI endpoint.
    Falls back to simulated data if anything fails.
    """
    device_id = device_id or DEVICE_ID
    user_id = user_id or USER_ID

    if not AZURE_API_KEY:
        print("No AZURE_API_KEY set - using simulated data.")
        return get_simulated_reading()

    try:
        params = {}
        if device_id:
            params["deviceID"] = device_id
        if user_id:
            params["userID"] = user_id

        # Confirmed by Audrey: header name is x-api-key (lowercase)
        headers = {
            "x-api-key": AZURE_API_KEY
        }

        response = requests.get(
            f"{AZURE_API_BASE_URL}/data",
            params=params,
            headers=headers,
            timeout=5
        )

        if response.status_code == 403:
            print(f"Azure API rejected the security token.")
            return get_simulated_reading()

        if response.status_code != 200:
            print(f"Azure API returned status {response.status_code}.")
            return get_simulated_reading()

        result = response.json()

        # Response shape: {"status": ..., "count": ..., "data": [...]}
        data_list = result.get("data", [])

        if not data_list or len(data_list) == 0:
            print("No data in Azure yet - using simulated data.")
            return get_simulated_reading()

        # Take the most recent entry
        latest = data_list[-1]
        parsed = parse_azure_response(latest)
        return parsed if parsed else get_simulated_reading()

    except requests.exceptions.RequestException as e:
        print(f"Error connecting to Azure IoT: {e}")
        return get_simulated_reading()
    except Exception as e:
        print(f"Unexpected error: {e}")
        return get_simulated_reading()


def get_reading():
    """Main function called from app.py."""
    return get_live_reading()
