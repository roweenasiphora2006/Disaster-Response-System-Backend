import geopandas as gpd
import numpy as np
import rasterio
from rasterio.features import shapes

DAMAGE_CLASSES = {
    1: "intact",
    2: "damaged",
    3: "major-damage",
    4: "destroyed",
}

DAMAGE_SEVERITY = {
    "intact": 0,
    "damaged": 1,
    "minor-damage": 1,
    "major-damage": 2,
    "destroyed": 3,
}


def parse_damage_geotiff(tif_path: str) -> gpd.GeoDataFrame:
    """Convert supported damage classes in a GeoTIFF to geographic polygons."""
    with rasterio.open(tif_path) as src:
        image = src.read(1, masked=True)
        valid_pixels = image.compressed()
        unsupported = set(map(int, set(valid_pixels))) - set(DAMAGE_CLASSES) - {0}
        if unsupported:
            raise ValueError(f"Unsupported damage class value(s) in TIFF: {sorted(unsupported)}")

        if src.crs is None:
            raise ValueError(f"Damage raster has no coordinate reference system: {tif_path}")

        features = [
            {"properties": {"raster_val": int(value)}, "geometry": geometry}
            for geometry, value in shapes(
                image.filled(0),
                mask=~np.ma.getmaskarray(image),
                transform=src.transform,
            )
            if int(value) in DAMAGE_CLASSES
        ]
        if not features:
            raise ValueError("No damage classes found in TIFF.")

        damage_gdf = gpd.GeoDataFrame.from_features(features, crs=src.crs)
        damage_gdf["damage_class"] = damage_gdf["raster_val"].map(DAMAGE_CLASSES)
        return damage_gdf.to_crs(4326)


def classify_building_footprints(
    buildings_path: str,
    damage_gdf: gpd.GeoDataFrame,
) -> gpd.GeoDataFrame:
    """Assign each building its dominant intersecting raster damage class."""
    buildings = gpd.read_file(buildings_path)
    if buildings.crs is None:
        raise ValueError(f"Building footprints have no coordinate reference system: {buildings_path}")

    buildings = buildings.to_crs(4326).reset_index(drop=True)
    metric_crs = buildings.estimate_utm_crs()
    if metric_crs is None:
        raise ValueError("Unable to determine a metric CRS for building damage classification.")

    buildings_metric = buildings.to_crs(metric_crs)
    damage_metric = damage_gdf.to_crs(metric_crs).reset_index(drop=True)
    damage_index = damage_metric.sindex

    classes = []
    for building in buildings_metric.geometry:
        intersections = {}
        candidate_indices = damage_index.query(building, predicate="intersects")
        for candidate_index in candidate_indices:
            damage_polygon = damage_metric.geometry.iloc[candidate_index]
            overlap_area = building.intersection(damage_polygon).area
            if overlap_area <= 0:
                continue
            damage_class = damage_metric.iloc[candidate_index]["damage_class"]
            intersections[damage_class] = intersections.get(damage_class, 0.0) + overlap_area

        if intersections:
            classes.append(
                max(
                    intersections,
                    key=lambda damage_class: (
                        intersections[damage_class],
                        DAMAGE_SEVERITY.get(damage_class, 0),
                    ),
                )
            )
        else:
            classes.append("unclassified")

    buildings["damage_class"] = classes
    return buildings
