
import streamlit as st
import requests
import pandas as pd
from openai import OpenAI

# =====================================================
# PAGE CONFIGURATION
# =====================================================

st.set_page_config(
    page_title="AI Weather Forecast",
    page_icon="🌦️",
    layout="wide"
)

st.title("🌦️ AI Weather Forecast & Update")
st.caption(
    "Live weather conditions, forecasts and "
    "NVIDIA AI-powered weather insights"
)

# =====================================================
# API CONFIGURATION
# =====================================================

NVIDIA_MODEL = "nvidia/nemotron-3.5-lightning-30b-a3b"

GEOCODING_URL = "https://geocoding-api.open-meteo.com/v1/search"
WEATHER_URL = "https://api.open-meteo.com/v1/forecast"


# =====================================================
# WEATHER CODE DESCRIPTION
# =====================================================

def weather_description(code):

    descriptions = {
        0: "Clear Sky",
        1: "Mainly Clear",
        2: "Partly Cloudy",
        3: "Overcast",
        45: "Fog",
        48: "Depositing Rime Fog",
        51: "Light Drizzle",
        53: "Moderate Drizzle",
        55: "Dense Drizzle",
        56: "Freezing Drizzle",
        57: "Heavy Freezing Drizzle",
        61: "Slight Rain",
        63: "Moderate Rain",
        65: "Heavy Rain",
        66: "Freezing Rain",
        67: "Heavy Freezing Rain",
        71: "Slight Snow",
        73: "Moderate Snow",
        75: "Heavy Snow",
        77: "Snow Grains",
        80: "Slight Rain Showers",
        81: "Moderate Rain Showers",
        82: "Violent Rain Showers",
        85: "Snow Showers",
        86: "Heavy Snow Showers",
        95: "Thunderstorm",
        96: "Thunderstorm with Hail",
        99: "Heavy Thunderstorm with Hail"
    }

    try:
        return descriptions.get(int(code), "Unknown Condition")
    except (TypeError, ValueError):
        return "Unknown Condition"


def weather_emoji(code):

    code = int(code)

    if code == 0:
        return "☀️"
    elif code in [1, 2]:
        return "🌤️"
    elif code == 3:
        return "☁️"
    elif code in [45, 48]:
        return "🌫️"
    elif code in [51, 53, 55, 56, 57]:
        return "🌦️"
    elif code in [61, 63, 65, 66, 67, 80, 81, 82]:
        return "🌧️"
    elif code in [71, 73, 75, 77, 85, 86]:
        return "❄️"
    elif code in [95, 96, 99]:
        return "⛈️"

    return "🌡️"


# =====================================================
# CITY SEARCH
# =====================================================

@st.cache_data(ttl=3600)
def search_city(city_name):

    params = {
        "name": city_name,
        "count": 5,
        "language": "en",
        "format": "json"
    }

    response = requests.get(
        GEOCODING_URL,
        params=params,
        timeout=20
    )

    response.raise_for_status()

    data = response.json()

    return data.get("results", [])


# =====================================================
# FETCH WEATHER DATA
# =====================================================

@st.cache_data(ttl=900)
def get_weather(latitude, longitude, unit):

    temperature_unit = (
        "fahrenheit" if unit == "Fahrenheit" else "celsius"
    )

    params = {
        "latitude": latitude,
        "longitude": longitude,
        "current": (
            "temperature_2m,"
            "relative_humidity_2m,"
            "apparent_temperature,"
            "is_day,"
            "precipitation,"
            "rain,"
            "showers,"
            "snowfall,"
            "weather_code,"
            "cloud_cover,"
            "pressure_msl,"
            "surface_pressure,"
            "wind_speed_10m,"
            "wind_direction_10m,"
            "wind_gusts_10m"
        ),
        "hourly": (
            "temperature_2m,"
            "relative_humidity_2m,"
            "apparent_temperature,"
            "precipitation_probability,"
            "precipitation,"
            "weather_code,"
            "wind_speed_10m,"
            "uv_index"
        ),
        "daily": (
            "weather_code,"
            "temperature_2m_max,"
            "temperature_2m_min,"
            "apparent_temperature_max,"
            "apparent_temperature_min,"
            "sunrise,"
            "sunset,"
            "daylight_duration,"
            "uv_index_max,"
            "precipitation_sum,"
            "rain_sum,"
            "precipitation_probability_max,"
            "wind_speed_10m_max"
        ),
        "temperature_unit": temperature_unit,
        "wind_speed_unit": "kmh",
        "precipitation_unit": "mm",
        "forecast_days": 7,
        "timezone": "auto"
    }

    response = requests.get(
        WEATHER_URL,
        params=params,
        timeout=30
    )

    response.raise_for_status()

    return response.json()


# =====================================================
# NVIDIA AI WEATHER ANALYSIS
# =====================================================

def generate_ai_report(city, current, daily, unit):

    api_key = st.secrets["NVIDIA_API_KEY"]

    client = OpenAI(
        base_url="https://integrate.api.nvidia.com/v1",
        api_key=api_key,
        timeout=90.0,
        max_retries=2
    )

    current_weather = {
        "temperature": current.get("temperature_2m"),
        "feels_like": current.get("apparent_temperature"),
        "humidity": current.get("relative_humidity_2m"),
        "precipitation": current.get("precipitation"),
        "rain": current.get("rain"),
        "wind_speed": current.get("wind_speed_10m"),
        "wind_gusts": current.get("wind_gusts_10m"),
        "wind_direction": current.get("wind_direction_10m"),
        "cloud_cover": current.get("cloud_cover"),
        "pressure": current.get("pressure_msl"),
        "condition": weather_description(
            current.get("weather_code", -1)
        )
    }

    daily_df = pd.DataFrame(daily)

    forecast_data = daily_df.to_string(index=False)

    prompt = f"""
You are a professional weather information assistant.

LOCATION: {city}

TEMPERATURE UNIT: {unit}

CURRENT WEATHER:
{current_weather}

SEVEN-DAY FORECAST:
{forecast_data}

Create a professional weather report with these sections:

1. Current Weather Summary
2. Today's Weather Explanation
3. Seven-Day Weather Overview
4. Temperature Trends
5. Rainfall and Precipitation Analysis
6. Wind and Humidity Observations
7. UV Index and Sun Exposure Information
8. Outdoor Activity Suggestions
9. Practical Weather Precautions

IMPORTANT:
- Use only the supplied weather data.
- Do not invent weather conditions or measurements.
- Clearly distinguish current readings from forecasts.
- Mention dates when discussing forecast days.
- If data is missing, say it is unavailable.
- Do not claim certainty about future weather.
- Do not give medical diagnoses or treatment advice.
- Keep the report clear and easy to understand.
"""

    response = client.chat.completions.create(
        model=NVIDIA_MODEL,
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a factual weather analysis assistant. "
                    "Explain weather data clearly and never invent readings."
                )
            },
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.4,
        max_tokens=1600,
        stream=False,
        extra_body={
            "chat_template_kwargs": {
                "enable_thinking": False
            }
        }
    )

    return response.choices[0].message.content


# =====================================================
# SIDEBAR
# =====================================================

st.sidebar.header("📍 Weather Settings")

city_input = st.sidebar.text_input(
    "Enter City Name",
    value="Kolkata"
)

unit = st.sidebar.selectbox(
    "Temperature Unit",
    ["Celsius", "Fahrenheit"]
)

search_button = st.sidebar.button(
    "Get Weather Update",
    type="primary",
    use_container_width=True
)

st.sidebar.divider()

st.sidebar.info(
    "Weather data: Open-Meteo\n\n"
    "AI weather analysis: NVIDIA Nemotron"
)


# =====================================================
# SEARCH AND SAVE WEATHER
# =====================================================

if search_button:

    if not city_input.strip():

        st.error("Please enter a city name.")

    else:

        try:

            with st.spinner("Searching for your city..."):

                locations = search_city(city_input.strip())

            if not locations:

                st.error(
                    "City not found. Please check the spelling."
                )

            elif len(locations) > 1:

                st.session_state["city_choices"] = locations
                st.session_state["city_search_name"] = city_input.strip()

            else:

                st.session_state["selected_location"] = locations[0]
                st.session_state["city_choices"] = []

        except requests.exceptions.RequestException as e:

            st.error(f"Location search failed: {e}")


# =====================================================
# CITY SELECTION WHEN MULTIPLE RESULTS EXIST
# =====================================================

choices = st.session_state.get("city_choices", [])

if choices:

    st.subheader("Select Your City")

    options = {
        (
            f"{item['name']}, "
            f"{item.get('admin1', '')}, "
            f"{item.get('country', '')}"
        ): item
        for item in choices
    }

    selected_label = st.selectbox(
        "Matching locations",
        list(options.keys())
    )

    if st.button("Confirm City", type="primary"):

        st.session_state["selected_location"] = options[
            selected_label
        ]

        st.session_state["city_choices"] = []

        st.rerun()


# =====================================================
# LOAD AND DISPLAY WEATHER
# =====================================================

location = st.session_state.get("selected_location")

if location:

    try:

        latitude = location["latitude"]
        longitude = location["longitude"]

        city = location["name"]

        region = location.get("admin1", "")
        country = location.get("country", "")

        display_city = ", ".join(
            part for part in [city, region, country] if part
        )

        with st.spinner("Loading weather information..."):

            weather_data = get_weather(
                latitude,
                longitude,
                unit
            )

        current = weather_data["current"]
        daily = weather_data["daily"]
        hourly = weather_data["hourly"]

        current_code = current.get("weather_code", -1)

        current_condition = weather_description(current_code)

        st.divider()

        st.subheader(f"📍 Weather Report: {display_city}")

        st.caption(
            f"Local observation time: "
            f"{current.get('time', 'Not available')}"
        )

        st.markdown("### 🌤️ Current Weather")

        st.markdown(
            f"## {weather_emoji(current_code)} {current_condition}"
        )

        temperature_symbol = "°F" if unit == "Fahrenheit" else "°C"

        c1, c2, c3, c4 = st.columns(4)

        c1.metric(
            "Temperature",
            f"{current.get('temperature_2m', 'N/A')} {temperature_symbol}"
        )

        c2.metric(
            "Feels Like",
            f"{current.get('apparent_temperature', 'N/A')} {temperature_symbol}"
        )

        c3.metric(
            "Humidity",
            f"{current.get('relative_humidity_2m', 'N/A')}%"
        )

        c4.metric(
            "Wind Speed",
            f"{current.get('wind_speed_10m', 'N/A')} km/h"
        )

        c5, c6, c7, c8 = st.columns(4)

        c5.metric(
            "Rainfall",
            f"{current.get('precipitation', 'N/A')} mm"
        )

        c6.metric(
            "Cloud Cover",
            f"{current.get('cloud_cover', 'N/A')}%"
        )

        c7.metric(
            "Wind Gusts",
            f"{current.get('wind_gusts_10m', 'N/A')} km/h"
        )

        c8.metric(
            "Pressure",
            f"{current.get('pressure_msl', 'N/A')} hPa"
        )

        st.divider()

        # =============================================
        # 7-DAY FORECAST
        # =============================================

        st.subheader("📅 7-Day Weather Forecast")

        forecast_df = pd.DataFrame({
            "Date": daily["time"],
            "Weather": [
                weather_description(code)
                for code in daily["weather_code"]
            ],
            "Max Temperature": daily["temperature_2m_max"],
            "Min Temperature": daily["temperature_2m_min"],
            "Rain Probability (%)": daily[
                "precipitation_probability_max"
            ],
            "Rainfall (mm)": daily["precipitation_sum"],
            "Max Wind (km/h)": daily["wind_speed_10m_max"],
            "Maximum UV Index": daily["uv_index_max"]
        })

        st.dataframe(
            forecast_df,
            use_container_width=True,
            hide_index=True
        )

        # =============================================
        # TEMPERATURE CHART
        # =============================================

        st.subheader("🌡️ Temperature Forecast")

        temperature_df = pd.DataFrame({
            "Date": daily["time"],
            "Maximum": daily["temperature_2m_max"],
            "Minimum": daily["temperature_2m_min"]
        })

        temperature_df = temperature_df.set_index("Date")

        st.line_chart(
            temperature_df,
            use_container_width=True
        )

        # =============================================
        # HOURLY FORECAST
        # =============================================

        st.divider()

        st.subheader("🕒 Next 24 Hours Forecast")

        hourly_df = pd.DataFrame({
            "Time": pd.to_datetime(hourly["time"]),
            "Temperature": hourly["temperature_2m"],
            "Rain Probability": hourly[
                "precipitation_probability"
            ],
            "Rainfall": hourly["precipitation"],
            "Humidity": hourly["relative_humidity_2m"],
            "Wind Speed": hourly["wind_speed_10m"],
            "UV Index": hourly["uv_index"],
            "Weather Code": hourly["weather_code"]
        })

        # Find the current hour in the local forecast timeline
        current_time = pd.to_datetime(
            current.get("time")
        )

        hourly_df = hourly_df[
            hourly_df["Time"] >= current_time
        ].head(24)

        if not hourly_df.empty:

            chart_df = hourly_df.set_index("Time")

            st.markdown("**Hourly Temperature**")

            st.line_chart(
                chart_df[["Temperature"]],
                use_container_width=True
            )

            st.markdown("**Hourly Rain Probability**")

            st.bar_chart(
                chart_df[["Rain Probability"]],
                use_container_width=True
            )

            st.dataframe(
                hourly_df.drop(columns=["Weather Code"]),
                use_container_width=True,
                hide_index=True
            )

        # =============================================
        # SUNRISE AND SUNSET
        # =============================================

        st.divider()

        st.subheader("🌅 Sunrise & Sunset")

        s1, s2, s3 = st.columns(3)

        s1.metric(
            "Sunrise",
            daily["sunrise"][0].split("T")[-1]
        )

        s2.metric(
            "Sunset",
            daily["sunset"][0].split("T")[-1]
        )

        daylight_hours = (
            daily["daylight_duration"][0] / 3600
        )

        s3.metric(
            "Daylight Duration",
            f"{daylight_hours:.1f} hours"
        )

        # =============================================
        # NVIDIA AI REPORT
        # =============================================

        st.divider()

        st.subheader("🤖 NVIDIA AI Weather Analysis")

        if st.button(
            "Generate AI Weather Report",
            type="primary"
        ):

            try:

                with st.spinner(
                    "NVIDIA AI is analysing the weather..."
                ):

                    report = generate_ai_report(
                        display_city,
                        current,
                        daily,
                        unit
                    )

                    st.session_state["weather_ai_report"] = report

            except Exception as e:

                st.error(f"NVIDIA API error: {e}")

        if st.session_state.get("weather_ai_report"):

            st.markdown(
                st.session_state["weather_ai_report"]
            )

            st.download_button(
                "📥 Download Weather Report",
                data=st.session_state["weather_ai_report"],
                file_name="AI_Weather_Report.txt",
                mime="text/plain"
            )

        # =============================================
        # RAW DATA DOWNLOAD
        # =============================================

        st.divider()

        st.subheader("📥 Download Weather Data")

        csv_data = forecast_df.to_csv(index=False)

        st.download_button(
            "Download 7-Day Forecast CSV",
            data=csv_data,
            file_name="Weather_7_Day_Forecast.csv",
            mime="text/csv"
        )

        st.caption(
            "Weather source: Open-Meteo. "
            "AI analysis: NVIDIA Nemotron. "
            "Forecasts are model-based and may change."
        )

    except requests.exceptions.RequestException as e:

        st.error(f"Unable to retrieve weather data: {e}")

    except Exception as e:

        st.error(f"Weather application error: {e}")

else:

    st.info(
        "Enter a city in the sidebar and click "
        "'Get Weather Update' to view the forecast."
    )

    st.markdown(
        "### Available features\n"
        "- Current weather conditions\n"
        "- 7-day weather forecast\n"
        "- Next 24 hours forecast\n"
        "- Temperature and rainfall charts\n"
        "- Humidity, wind and UV index\n"
        "- Sunrise and sunset\n"
        "- NVIDIA AI weather report"
    )
