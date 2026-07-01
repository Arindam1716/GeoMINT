import ee
import os
import time
from datetime import datetime, timedelta

try:
    ee.Initialize()
except Exception as e:
    ee.Authenticate()
    ee.Initialize(project='id of project created on gee needed')

CITIES_CONFIG = {
    "delhi": {
        "roi": ee.Geometry.Rectangle([76.48, 27.97, 77.82, 29.32]),
        "scale_s5p": 500,
        "scale_era5": 1000,
        "split": "train"
    },
    "agra": {
        "roi": ee.Geometry.Rectangle([77.85, 27.05, 78.10, 27.30]),
        "scale_s5p": 500,
        "scale_era5": 1000,
        "split": "test"
    }
}

START_DATE = "2019-01-01"
END_DATE = "2021-12-31"
BASE_DIR = "data"

for city_name, config in CITIES_CONFIG.items():
    split_folder = config["split"]
    os.makedirs(os.path.join(BASE_DIR, split_folder, "sentinel", city_name), exist_ok=True)
    os.makedirs(os.path.join(BASE_DIR, split_folder, "era5", city_name), exist_ok=True)

def get_sentinel_daily(date_str):
    start = ee.Date(date_str)
    end = start.advance(1, 'day')
    
    no2 = ee.ImageCollection('COPERNICUS/S5P/OFFL/L3_NO2').filterDate(start, end).select('NO2_column_number_density').median()
    so2 = ee.ImageCollection('COPERNICUS/S5P/OFFL/L3_SO2').filterDate(start, end).select('SO2_column_number_density').median()
    co  = ee.ImageCollection('COPERNICUS/S5P/OFFL/L3_CO').filterDate(start, end).select('CO_column_number_density').median()
    o3  = ee.ImageCollection('COPERNICUS/S5P/OFFL/L3_O3').filterDate(start, end).select('O3_column_number_density').median()
    
    combined = ee.Image.cat([no2, so2, co, o3]).rename(['NO2', 'SO2', 'CO', 'O3'])
    return combined

def get_era5_daily(date_str):
    start = ee.Date(date_str)
    end = start.advance(1, 'day')
    
    era5_coll = ee.ImageCollection('ECMWF/ERA5_LAND/HOURLY') \
                  .filterDate(start, end) \
                  .select(['temperature_2m', 'u_component_of_wind_10m', 'v_component_of_wind_10m', 'total_precipitation'])
    
    combined = era5_coll.median().rename(['temp_2m', 'u_wind', 'v_wind', 'precip'])
    return combined

def download_raster(image, geometry, filename, scale):
    try:
        url = image.getDownloadURL({
            'scale': scale,
            'crs': 'EPSG:4326',
            'region': geometry,
            'format': 'GEO_TIFF'
        })
        
        import requests
        response = requests.get(url, timeout=30)
        if response.status_code == 200:
            with open(filename, 'wb') as f:
                f.write(response.content)
            print(f"Successfully downloaded: {filename}")
            return True
        else:
            print(f"Server error for {filename}: Status {response.status_code}")
            return False
    except Exception as e:
        print(f"Failed to export {filename}: {str(e)}")
        return False

current_dt = datetime.strptime(START_DATE, "%Y-%m-%d")
end_dt = datetime.strptime(END_DATE, "%Y-%m-%d")

print(f"Initiating multi-region train/test split download pipeline...")

while current_dt <= end_dt:
    date_str = current_dt.strftime("%Y-%m-%d")
    print(f"\n" + "-"*40)
    print(f" TIME ITERATION: {date_str}")
    print("-"*40)
    
    for city_name, config in CITIES_CONFIG.items():
        split_folder = config["split"]
        print(f"Processing region: [{city_name.upper()}] -> Saving to {split_folder}")
        
        s5p_img = get_sentinel_daily(date_str)
        era5_img = get_era5_daily(date_str)
        
        s5p_out_path = os.path.join(BASE_DIR, split_folder, "sentinel", city_name, f"Sentinel_Branch_{date_str}.tif")
        era5_out_path = os.path.join(BASE_DIR, split_folder, "era5", city_name, f"ERA5_Branch_{date_str}.tif")
        
        download_raster(s5p_img, config["roi"], s5p_out_path, scale=config["scale_s5p"])
        download_raster(era5_img, config["roi"], era5_out_path, scale=config["scale_era5"])
    
    time.sleep(1.5)
    current_dt += timedelta(days=1)

print("\nPipeline Execution Finished! Folders are isolated inside data/train/ and data/test/")