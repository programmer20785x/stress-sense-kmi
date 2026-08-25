"""
Azure IoT Integration
Fetches real wearable readings from Audrey's FastAPI endpoint instead of
using simulated data. Falls back to simulated data if the API call fails
or if no real data exists yet.
"""

import os
import requests

# --- CONFIG ---
# Set these as environment variables on Render (and locally via export)
AZURE_API_BASE_URL = os.environ.get(
    "AZURE_API_BASE_URL",
    "https://sagexp-api-bvathhbbdte9hdar.uksouth-01.azurewebsites.net/data"
)
AZURE_API_KEY = os.environ.get("AZURE_API_KEY", "")

# Optional - leave blank to fetch whatever data exists
DEVICE_ID = os.environ.get("DEVICE_ID", "")
USER_ID = os.environ.get("USER_ID", "")


def get_simulated_reading():
    """Fallback simulated data - used if real data isn't available yet."""
    return {
        "stress_prediction": "stressed",
        "confidence": 87,
        "sensors": [
            {"name": "Skin Conductivity (GSR)", "contribution": 60, "deviation": "+2.3 SD above baseline"},
            {"name": "Heart Rate Variability (HRV)", "contribution": 30, "deviation": "-18ms below average"},
            {"name": "Motion", "contribution": 10, "deviation": "Within normal range"},
        ],
        "source": "simulated"
    }


def parse_azure_response(data):
    """
    Convert Audrey's raw JSON response into the format our frontend expects.
    NOTE: This assumes a structure based on what was discussed. Once real
    data comes through, we may need to xxxxxxxxx===adjust field names to match exactly
    what Temmy's device actually sends.
    """
    try:
        # Adjust these field names once we see real data structure
        prediction = data.get("stress_prediction", "unknown")
        confidence = data.get("confidence", 0)
        weights = data.get("feature_weights", {})
        deviations = data.get("baseline_deviations", {})

        sensors = []
        sensor_labels = {
            "GSR": "Skin Conductivity (GSR)",
            "HRV": "Heart Rate Variability (HRV)",
            "motion": "Motion"
        }

        for key, label in sensor_labels.items():
            if key in weights:
                sensors.append({
                    "name": label,
                    "contribution": int(weights.get(key, 0) * 100),
                    "deviation": deviations.get(key, "No deviation data")
                })

        return {
            "stress_prediction": prediction,
            "confidence": int(confidence * 100) if confidence <= 1 else int(confidence),
            "sensors": sensors,
            "source": "live"
        }
    except Exception as e:
        print(f"Error parsing Azure response: {e}")
        return None


def get_live_reading(device_id=None, user_id=None):
    """
    Fetch the latest reading from Azure IoT.
    Falls back to simulated data if the request fails or returns no data.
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

        # Confirmed from /docs "Authorize" dialog: header name is X-API-Key
        headers = {
            "x-api-key": AZURE_API_KEY
        }
    

        response = requests.get(
            f"{AZURE_API_BASE_URL}",
            params=params,
            headers=headers,    
            timeout=5
        )
        print(response)

        if response.status_code == 403:
            print(f"Azure API rejected the security token: {response.text}")
            return get_simulated_reading()

        if response.status_code != 200:
            print(f"Azure API returned status {response.status_code}: {response.text}")
            return get_simulated_reading()

        result = response.json()

        # Confirmed response shape from /docs: {"status", "count", "data"}
        data_list = result.get("data", [])

        if not data_list or len(data_list) == 0:
            print("No data in Azure yet - using simulated data.")
            return get_simulated_reading()

        # Take the most recent entry (assume last item is most recent)
        latest = data_list[-1]

        parsed = parse_azure_response(latest)
        return parsed if parsed else get_simulated_reading()

    except requests.exceptions.RequestException as e:
        print(f"Error connecting to Azure IoT: {e}")
        return get_simulated_reading()
    except Exception as e:
        print(f"Unexpected error fetching live reading: {e}")
        return get_simulated_reading()


def get_reading():
    """
    Main function to call from app.py.
    Tries live data first, falls back to simulated automatically.
    """
    return get_live_reading()
