import pandas as pd
import numpy as np
import os

def generate_barak_dataset(output_path: str):
    # Set random seed for reproducibility
    np.random.seed(42)
    
    # 1969 to 2018 is 50 years -> 600 months
    years = np.repeat(np.arange(1969, 2019), 12)
    months = np.tile(np.arange(1, 13), 50)
    
    # Create lists to hold meteorological variables
    rainfall = []
    tmax = []
    solar_rad = []
    humidity = []
    evap = []
    
    # Generate realistic seasonal patterns for Assam / Barak Basin
    for m in months:
        # Monsoon is June-September (months 6, 7, 8, 9)
        if m in [6, 7, 8, 9]:
            # Heavy rainfall: 300 to 750 mm
            p = np.random.uniform(300, 750)
            # High humidity: 80% to 92%
            h = np.random.uniform(80, 92)
            # Warm temps: 28 to 33 °C
            t = np.random.uniform(28, 33)
            # Medium solar radiation due to cloud cover: 12 to 16 W/m^2
            s = np.random.uniform(12, 16)
        # Pre-monsoon: April-May (months 4, 5)
        elif m in [4, 5]:
            p = np.random.uniform(100, 250)
            h = np.random.uniform(70, 80)
            t = np.random.uniform(26, 31)
            s = np.random.uniform(18, 22) # High solar radiation (clearer skies)
        # Post-monsoon: October-November (months 10, 11)
        elif m in [10, 11]:
            p = np.random.uniform(50, 120)
            h = np.random.uniform(75, 82)
            t = np.random.uniform(24, 28)
            s = np.random.uniform(14, 18)
        # Winter: December-March (months 12, 1, 2, 3)
        else:
            p = np.random.uniform(5, 30)
            h = np.random.uniform(60, 70)
            t = np.random.uniform(16, 23)
            s = np.random.uniform(13, 17)
            
        # Evapotranspiration is higher in summer and pre-monsoon, lower in winter
        pet = 0.15 * t + 0.1 * s + 0.05 * (100 - h) * np.random.uniform(0.8, 1.2)
        # Scale PET to represent monthly cumulative values (approx 40mm to 130mm)
        pet = max(30, pet * 20)
        
        rainfall.append(p)
        tmax.append(t)
        solar_rad.append(s)
        humidity.append(h)
        evap.append(pet)
        
    df = pd.DataFrame({
        "HYBAS_ID": 99999,
        "year": years,
        "month": months,
        "rainfall_mm": rainfall,
        "tmax_value": tmax,
        "solar_radiation": solar_rad,
        "humidity": humidity,
        "evapotranspiration": evap
    })
    
    # Generate River Discharge (m^3/s) based on a physical water-balance autoregressive relationship
    # Q_t = 0.35 * Q_{t-1} + 1.2 * Rainfall_t - 0.5 * Evap_t + Noise
    discharge = []
    current_q = 150.0  # Initial flow discharge
    
    for i in range(len(df)):
        p = df.loc[i, "rainfall_mm"]
        e = df.loc[i, "evapotranspiration"]
        
        # Hydrological flow estimation with seasonal variations and noise
        q_rain = 1.35 * p
        q_evap = -0.4 * e
        q_lag = 0.32 * current_q
        noise = np.random.normal(0, 25)
        
        # Calculate discharge
        next_q = q_lag + q_rain + q_evap + noise
        
        # Ensure physical boundaries (minimum flow in winter is around 30 m^3/s)
        next_q = max(30.0, next_q)
        discharge.append(next_q)
        current_q = next_q
        
    df["discharge_m3s"] = discharge
    
    # Save coordinates (Barak River Basin center: Latitude 24.8, Longitude 92.8)
    df["latitude"] = 24.8
    df["longitude"] = 92.8
    
    # Make sure output directory exists
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"Generated {len(df)} monthly records of synthetic Barak Basin data at {output_path}")

if __name__ == "__main__":
    generate_barak_dataset("data/barak_basin_data.csv")
