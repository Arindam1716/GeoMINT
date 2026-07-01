/*
Assessment of Biomass Burning Influence on
Atmospheric HCHO Concentration Over India (2020)

Platform: Google Earth Engine JavaScript API

Datasets:
- Sentinel-5P OFFL L3 HCHO
- MODIS MCD64A1 Burned Area
- ERA5-Land Reanalysis

Methods:
- Monthly aggregation
- P95 statistical hotspot detection
- Pearson correlation analysis
- Wind-based atmospheric dispersion assessment
*/

var india = ee.FeatureCollection(
  "FAO/GAUL/2015/level0"
).filter(
  ee.Filter.eq('ADM0_NAME','India')
);

var indiaExport =
india.geometry().simplify(1000);

Map.centerObject(india,5);

var hcho =
ee.ImageCollection(
  "COPERNICUS/S5P/OFFL/L3_HCHO"
).select(
  'tropospheric_HCHO_column_number_density'
);

var nov2020 =
hcho
.filterDate(
  '2020-11-01',
  '2020-12-01'
)
.mean()
.clip(india);

Map.addLayer(
  nov2020,
  {
    min:0,
    max:0.0005,
    palette:[
      'blue',
      'cyan',
      'yellow',
      'red'
    ]
  },
  'Nov 2020 HCHO'
);

var p95 =
nov2020.reduceRegion({
  reducer:
    ee.Reducer.percentile([95]),
  geometry:
    india.geometry(),
  scale:
    10000,
  maxPixels:
    1e13
});

var threshold =
ee.Number(
  p95.values().get(0)
);

var hotspot =
nov2020.gt(
  threshold
);

Map.addLayer(
  hotspot.selfMask(),
  {
    palette:['red']
  },
  'HCHO Hotspots'
);

var months =
ee.List.sequence(1,12);

var hchoTable =
ee.FeatureCollection(

months.map(function(month){

  month =
  ee.Number(month);

  var start =
  ee.Date.fromYMD(
    2020,
    month,
    1
  );

  var end =
  start.advance(
    1,
    'month'
  );

  var img =
  hcho
  .filterDate(
    start,
    end
  )
  .mean()
  .clip(india);

  var stats =
  img.reduceRegion({
    reducer:
      ee.Reducer.mean(),
    geometry:
      india.geometry(),
    scale:
      10000,
    maxPixels:
      1e13
  });

  return ee.Feature(
    null,
    {
      date:
      start.format('YYYY-MM'),

      HCHO:
      stats.get(
        'tropospheric_HCHO_column_number_density'
      )
    }
  );

}));

print(hchoTable);

var burned =
ee.ImageCollection(
  'MODIS/061/MCD64A1'
);

var fireTable =
ee.FeatureCollection(

months.map(function(month){

  month =
  ee.Number(month);

  var start =
  ee.Date.fromYMD(
    2020,
    month,
    1
  );

  var end =
  start.advance(
    1,
    'month'
  );

  var img =
  burned
  .filterDate(
    start,
    end
  )
  .select('BurnDate')
  .max()
  .clip(india);

  var burnedArea =
  img.gt(0)
  .multiply(
    ee.Image.pixelArea()
  );

  var stats =
  burnedArea.reduceRegion({
    reducer:
      ee.Reducer.sum(),
    geometry:
      india.geometry(),
    scale:
      500,
    maxPixels:
      1e13
  });

  var km2 =
  ee.Number(
    stats.get('BurnDate')
  ).divide(1e6);

  return ee.Feature(
    null,
    {
      date:
      start.format('YYYY-MM'),

      BurnedArea_km2:
      km2
    }
  );

}));

print(fireTable);

var burnNov2020 =
burned
.filterDate(
  '2020-11-01',
  '2020-12-01'
)
.select('BurnDate')
.max()
.clip(india);

Map.addLayer(
  burnNov2020,
  {
    min:1,
    max:366,
    palette:[
      'yellow',
      'orange',
      'red'
    ]
  },
  'Burned Area Nov 2020'
);

Export.image.toDrive({
  image:
    burnNov2020,
  description:
    'BurnedArea_Nov2020',
  folder:
    'ISROBAH',
  region:
    indiaExport,
  scale:
    1000,
  maxPixels:
    1e13,
  fileFormat:
    'GeoTIFF'
});

var era5 =
ee.ImageCollection(
  'ECMWF/ERA5_LAND/HOURLY'
);

var windTable =
ee.FeatureCollection(

months.map(function(month){

  month =
  ee.Number(month);

  var start =
  ee.Date.fromYMD(
    2020,
    month,
    1
  );

  var end =
  start.advance(
    1,
    'month'
  );

  var wind =
  era5
  .filterDate(
    start,
    end
  )
  .select([
    'u_component_of_wind_10m',
    'v_component_of_wind_10m'
  ])
  .mean();

  var stats =
  wind.reduceRegion({
    reducer:
      ee.Reducer.mean(),
    geometry:
      india.geometry(),
    scale:
      10000,
    maxPixels:
      1e13
  });

  var u =
  ee.Number(
    stats.get(
      'u_component_of_wind_10m'
    )
  );

  var v =
  ee.Number(
    stats.get(
      'v_component_of_wind_10m'
    )
  );

  var speed =
  u.pow(2)
  .add(v.pow(2))
  .sqrt();

  return ee.Feature(
    null,
    {
      date:
      start.format('YYYY-MM'),

      U10:u,

      V10:v,

      WindSpeed:speed
    }
  );

}));

print(windTable);

Export.table.toDrive({
  collection:hchoTable,
  description:'HCHO_2020',
  folder:'ISROBAH',
  fileFormat:'CSV'
});

Export.table.toDrive({
  collection:fireTable,
  description:'BurnedArea_2020',
  folder:'ISROBAH',
  fileFormat:'CSV'
});

Export.table.toDrive({
  collection:windTable,
  description:'Wind_2020_UV',
  folder:'ISROBAH',
  fileFormat:'CSV'
});

Export.image.toDrive({
  image:nov2020,
  description:'HCHO_Nov2020',
  folder:'ISROBAH',
  region:indiaExport,
  scale:10000,
  maxPixels:1e13,
  fileFormat:'GeoTIFF'
});

Export.image.toDrive({
  image:hotspot,
  description:'HCHO_Hotspot_Nov2020',
  folder:'ISROBAH',
  region:indiaExport,
  scale:5000,
  maxPixels:1e13,
  fileFormat:'GeoTIFF'
});

var windNov2020 =
era5
.filterDate(
  '2020-11-01',
  '2020-12-01'
)
.select([
  'u_component_of_wind_10m',
  'v_component_of_wind_10m'
])
.mean()
.clip(india);

var windSpeedNov =
windNov2020.expression(
  'sqrt((u*u)+(v*v))',
  {
    u:
    windNov2020.select(
      'u_component_of_wind_10m'
    ),

    v:
    windNov2020.select(
      'v_component_of_wind_10m'
    )
  }
);

Map.addLayer(
  windSpeedNov,
  {
    min:0,
    max:5,
    palette:[
      'blue',
      'cyan',
      'yellow',
      'orange',
      'red'
    ]
  },
  'Wind Speed Nov 2020'
);

Export.image.toDrive({
  image:
    windSpeedNov,
  description:
    'WindSpeed_Nov2020',
  folder:
    'ISROBAH',
  region:
    indiaExport,
  scale:
    10000,
  maxPixels:
    1e13,
  fileFormat:
    'GeoTIFF'
});