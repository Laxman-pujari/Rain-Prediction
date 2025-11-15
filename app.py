from flask import Flask,render_template,url_for,request,jsonify
from flask_cors import cross_origin
import pandas as pd
import numpy as np
import datetime
import pickle
import requests



app = Flask(__name__, template_folder="template")
model = pickle.load(open("./models/cat.pkl", "rb"))
print("Model Loaded")

@app.route("/",methods=['GET'])
@cross_origin()
def home():
	return render_template("index.html")

@app.route("/predict",methods=['GET', 'POST'])
@cross_origin()
def predict():
    if request.method == "POST":
        # DATE
        date = request.form.get('date', '').strip()
        if not date:
            return render_template("predictor.html", error="Please provide a date.")
        # HTML input type="date" returns 'YYYY-MM-DD'
        try:
            input_dt = pd.to_datetime(date, format="%Y-%m-%d")
        except Exception:
            return render_template("predictor.html", error="Invalid date format. Use YYYY-MM-DD.")
        day = float(input_dt.day)
        month = float(input_dt.month)
        # Compute display strings for input date and prediction target date (next day)
        target_dt = input_dt + pd.Timedelta(days=1)
        input_date_str = input_dt.strftime("%B %d, %Y")
        predicted_date_str = target_dt.strftime("%B %d, %Y")
        # Helper to parse floats and collect missing/invalid fields
        errors = []
        def get_float(name, label=None, default=0.0, required=True):
            label = label or name
            v = request.form.get(name, '')
            if v is None:
                v = ''
            v = str(v).strip()
            if v == "":
                if required:
                    errors.append(label)
                return default
            try:
                return float(v)
            except ValueError:
                errors.append(f"{label} (invalid)")
                return default

        # Parse required numeric inputs
        minTemp = get_float('mintemp', 'Minimum Temperature')
        maxTemp = get_float('maxtemp', 'Maximum Temperature')
        rainfall = get_float('rainfall', 'Rainfall')
        evaporation = get_float('evaporation', 'Evaporation', required=False)
        sunshine = get_float('sunshine', 'Sunshine', required=False)
        windGustSpeed = get_float('windgustspeed', 'Wind Gust Speed', required=False)
        windSpeed9am = get_float('windspeed9am', 'Wind Speed 9am', required=False)
        windSpeed3pm = get_float('windspeed3pm', 'Wind Speed 3pm', required=False)
        humidity9am = get_float('humidity9am', 'Humidity 9am', required=False)
        humidity3pm = get_float('humidity3pm', 'Humidity 3pm', required=False)
        pressure9am = get_float('pressure9am', 'Pressure 9am', required=False)
        pressure3pm = get_float('pressure3pm', 'Pressure 3pm', required=False)
        temp9am = get_float('temp9am', 'Temperature 9am', required=False)
        temp3pm = get_float('temp3pm', 'Temperature 3pm', required=False)
        cloud9am = get_float('cloud9am', 'Cloud 9am', required=False)
        cloud3pm = get_float('cloud3pm', 'Cloud 3pm', required=False)
        location = get_float('location', 'Location')
        winddDir9am = get_float('winddir9am', 'Wind Dir 9am')
        winddDir3pm = get_float('winddir3pm', 'Wind Dir 3pm')
        windGustDir = get_float('windgustdir', 'Wind Gust Dir')
        rainToday = get_float('raintoday', 'Rain Today')

        # If any required fields missing/invalid, re-render form with a helpful message
        if errors:
            msg = "Missing or invalid fields: " + ", ".join(errors)
            return render_template("predictor.html", error=msg)

        input_lst = [location , minTemp , maxTemp , rainfall , evaporation , sunshine ,
                     windGustDir , windGustSpeed , winddDir9am , winddDir3pm , windSpeed9am , windSpeed3pm ,
                     humidity9am , humidity3pm , pressure9am , pressure3pm , cloud9am , cloud3pm , temp9am , temp3pm ,
                     rainToday , month , day]
        pred = model.predict(input_lst)
        output = pred
        if output == 0:
            return render_template("after_sunny.html", predicted_date=predicted_date_str, input_date=input_date_str)
        else:
            return render_template("after_rainy.html", predicted_date=predicted_date_str, input_date=input_date_str)
    return render_template("predictor.html")

def degree_to_compass(deg):
    directions = ["N","NNE","NE","ENE","E","ESE","SE","SSE","S","SSW","SW","WSW","W","WNW","NW","NNW"]
    ix = int((deg % 360) / 22.5 + 0.5) % 16
    return directions[ix]

# Numeric encodings as defined in predictor.html for each select
DIR_CODE_9AM = {
    "N": 1, "W": 5, "S": 10, "E": 15, "NW": 2, "NE": 9, "SW": 7, "SE": 13,
    "NNW": 0, "NNE": 3, "SSW": 8, "SSE": 11, "WNW": 4, "WSW": 6, "ENE": 12, "ESE": 14,
}
DIR_CODE_3PM = {
    "N": 2, "W": 4, "S": 8, "E": 14, "NW": 0, "NE": 11, "SW": 9, "SE": 10,
    "NNW": 1, "NNE": 5, "SSW": 7, "SSE": 12, "WNW": 3, "WSW": 6, "ENE": 13, "ESE": 15,
}
DIR_CODE_GUST = {
    "N": 3, "W": 4, "S": 7, "E": 15, "NW": 1, "NE": 11, "SW": 9, "SE": 12,
    "NNW": 0, "NNE": 6, "SSW": 8, "SSE": 10, "WNW": 2, "WSW": 5, "ENE": 14, "ESE": 13,
}

# Map display names in Location select to numeric codes used by the model
LOCATION_CODE = {
    "Adelaide": 24, "Albany": 7, "Albury": 30, "AliceSprings": 46, "BadgerysCreek": 33,
    "Ballarat": 14, "Bendigo": 36, "Brisbane": 21, "Cairns": 2, "Cobar": 43,
    "CoffsHarbour": 9, "Dartmoor": 4, "Darwin": 11, "GoldCoast": 15, "Hobart": 17,
    "Katherine": 45, "Launceston": 23, "Melbourne": 28, "Melbourne Airport": 25,
    "Mildura": 44, "Moree": 42, "MountGambier": 5, "MountGinini": 12, "Newcastle": 19,
    "Nhil": 47, "NorahHead": 13, "NorfolkIsland": 6, "Nuriootpa": 32, "PearceRAAF": 40,
    "Penrith": 31, "Perth": 26, "Perth Airport": 35, "Portland": 1, "Richmond": 37,
    "Sale": 27, "Salmon Gums": 41, "Sydney": 10, "Sydney Airport": 16, "Townsville": 39,
    "Tuggeranong": 34, "Uluru": 49, "WaggaWagga": 38, "Walpole": 3, "Watsonia": 18,
    "William Town": 22, "Witchcliffe": 8, "Wollongong": 20, "Woomera": 48,
}

def cloud_percent_to_octas(percent):
    # Approximate conversion: 0–100% → 0–8 octas
    octas = round((percent or 0) / 12.5)
    return max(0, min(8, octas))

# Lightweight preview routes to visually check result pages styling
@app.route("/preview/after_sunny", methods=["GET"])
@cross_origin()
def preview_after_sunny():
    today = pd.Timestamp.today().normalize()
    return render_template(
        "after_sunny.html",
        predicted_date=(today + pd.Timedelta(days=1)).strftime("%B %d, %Y"),
        input_date=today.strftime("%B %d, %Y"),
    )

@app.route("/preview/after_rainy", methods=["GET"])
@cross_origin()
def preview_after_rainy():
    today = pd.Timestamp.today().normalize()
    return render_template(
        "after_rainy.html",
        predicted_date=(today + pd.Timedelta(days=1)).strftime("%B %d, %Y"),
        input_date=today.strftime("%B %d, %Y"),
    )

@app.route("/api/autofill", methods=["GET"])
@cross_origin()
def api_autofill():
    city = request.args.get("city", "").strip()
    date = request.args.get("date", "").strip()
    if not city or not date:
        return jsonify({"error": "Missing 'city' or 'date' (YYYY-MM-DD)."}), 400

    # 1) Geocode city → lat/lon (Open-Meteo geocoding, no key required)
    geo_url = f"https://geocoding-api.open-meteo.com/v1/search?name={city}&count=1&language=en&format=json"
    g = requests.get(geo_url, timeout=10).json()
    if not g.get("results"):
        return jsonify({"error": f"City '{city}' not found."}), 404
    res = g["results"][0]
    lat, lon = res["latitude"], res["longitude"]
    tz = res.get("timezone", "auto")
    canonical_city = res.get("name", city)

    # 2) Fetch hourly + daily weather for the date
    hourly_vars = ",".join([
        "temperature_2m", "relative_humidity_2m", "wind_speed_10m",
        "wind_direction_10m", "wind_gusts_10m", "surface_pressure", "cloud_cover"
    ])
    daily_vars = ",".join([
        "temperature_2m_max", "temperature_2m_min", "precipitation_sum", "sunshine_duration"
    ])
    wx_url = (
        "https://api.open-meteo.com/v1/forecast"
        f"?latitude={lat}&longitude={lon}"
        f"&hourly={hourly_vars}&daily={daily_vars}"
        f"&timezone={tz}&start_date={date}&end_date={date}"
    )
    w = requests.get(wx_url, timeout=15).json()
    if "hourly" not in w or "daily" not in w:
        return jsonify({"error": "Weather data unavailable for given date."}), 502

    # Daily values
    d = w["daily"]
    minTemp = float(d["temperature_2m_min"][0])
    maxTemp = float(d["temperature_2m_max"][0])
    rainfall = float(d["precipitation_sum"][0] or 0.0)
    sunshine_sec = d.get("sunshine_duration", [0])[0] or 0
    sunshine = float(sunshine_sec) / 3600.0  # hours
    evaporation = 0.0  # not provided; leave as 0.0 (you may edit manually)

    # Hourly arrays
    h = w["hourly"]
    times = h["time"]
    def idx_at(hhmm):
        for i, t in enumerate(times):
            if t.endswith(hhmm):
                return i
        return None

    ix_9 = idx_at("09:00")
    ix_15 = idx_at("15:00")

    # Helper to read hourly safely
    def hv(key, idx, default=0.0):
        try:
            val = h[key][idx]
            return float(val if val is not None else default)
        except Exception:
            return float(default)

    # 9am values
    temp9am = hv("temperature_2m", ix_9)
    windSpeed9am = hv("wind_speed_10m", ix_9)
    humidity9am = hv("relative_humidity_2m", ix_9)
    pressure9am_pa = hv("surface_pressure", ix_9)
    pressure9am = pressure9am_pa / 100.0  # Pa -> hPa
    cloud9am_pct = hv("cloud_cover", ix_9)
    cloud9am = cloud_percent_to_octas(cloud9am_pct)
    winddir9am_deg = hv("wind_direction_10m", ix_9)
    winddir9am_name = degree_to_compass(winddir9am_deg)
    winddir9am = DIR_CODE_9AM.get(winddir9am_name, 1)

    # 3pm values
    temp3pm = hv("temperature_2m", ix_15)
    windSpeed3pm = hv("wind_speed_10m", ix_15)
    humidity3pm = hv("relative_humidity_2m", ix_15)
    pressure3pm_pa = hv("surface_pressure", ix_15)
    pressure3pm = pressure3pm_pa / 100.0
    cloud3pm_pct = hv("cloud_cover", ix_15)
    cloud3pm = cloud_percent_to_octas(cloud3pm_pct)
    winddir3pm_deg = hv("wind_direction_10m", ix_15)
    winddir3pm_name = degree_to_compass(winddir3pm_deg)
    winddir3pm = DIR_CODE_3PM.get(winddir3pm_name, 2)

    # Gust: take max gust across day and its direction at that time
    gusts = h.get("wind_gusts_10m", [])
    windGustSpeed = float(max(gusts) if gusts else windSpeed3pm)
    ix_gust = gusts.index(max(gusts)) if gusts else ix_15
    gust_dir_deg = hv("wind_direction_10m", ix_gust)
    gust_dir_name = degree_to_compass(gust_dir_deg)
    windGustDir = DIR_CODE_GUST.get(gust_dir_name, 3)

    # Rain today: set based on whether precipitation_sum > 0
    rainToday = 1.0 if rainfall > 0 else 0.0

    # Location numeric code (if known)
    loc_code = LOCATION_CODE.get(canonical_city) or LOCATION_CODE.get(city) or None

    return jsonify({
        "city": canonical_city,
        "location": loc_code,  # may be None; you can choose manually
        "date": date,
        "mintemp": minTemp,
        "maxtemp": maxTemp,
        "rainfall": rainfall,
        "evaporation": evaporation,
        "sunshine": sunshine,
        "windgustspeed": windGustSpeed,
        "windspeed9am": windSpeed9am,
        "windspeed3pm": windSpeed3pm,
        "humidity9am": humidity9am,
        "humidity3pm": humidity3pm,
        "pressure9am": pressure9am,
        "pressure3pm": pressure3pm,
        "cloud9am": cloud9am,
        "cloud3pm": cloud3pm,
        "temp9am": temp9am,
        "temp3pm": temp3pm,
        "winddir9am": winddir9am,
        "winddir3pm": winddir3pm,
        "windgustdir": windGustDir,
        "raintoday": rainToday,
        "source": "open-meteo",
        "note": "You can adjust any field manually before predicting."
    })


if __name__=='__main__':
	import os
	port = int(os.environ.get('PORT', 5000))
	app.run(host='0.0.0.0', port=port, debug=False)