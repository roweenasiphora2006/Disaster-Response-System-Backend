import hashlib
import inspect
import json
import logging
import math
import os
import tempfile
import time
from pathlib import Path

import geopandas as gpd
import networkx as nx
import osmnx as ox
from pyproj import CRS, Transformer
from shapely.geometry import Point

from app.gis.spatial_analytics import OSM_CRITICAL_TAGS

logger = logging.getLogger(__name__)
NETWORK_TYPE = "drive"
CRITICAL_TAGS = OSM_CRITICAL_TAGS


class DisasterRouter:
    def __init__(
        self,
        bounds: tuple[float, float, float, float],
        cache_dir: str | Path | None = None,
        cache_ttl_hours: float = 24.0,
    ):
        self.bounds = self._validate_bounds(bounds)
        if cache_ttl_hours <= 0:
            raise ValueError("OSM graph cache TTL must be positive.")
        self.cache_ttl_seconds = cache_ttl_hours * 3600
        self.cache_dir = Path(
            cache_dir
            or os.environ.get(
                "OSMNX_CACHE_DIR",
                Path(__file__).resolve().parents[2] / "cache" / "osmnx",
            )
        )
        self.cache_dir.mkdir(parents=True, exist_ok=True)

        self.graph, self.graph_source = self._load_graph()
        self.critical_infrastructure, self.infrastructure_source = self._load_critical_infrastructure()

        for _, _, _, data in self.graph.edges(keys=True, data=True):
            base_weight = data.get("travel_time", data.get("length", 1.0))
            data["base_weight"] = float(base_weight)
            data["adjusted_weight"] = float(base_weight)
            data["risk_multiplier"] = 1.0
            data["risk_level"] = "low"
            data["is_blocked"] = False

    @staticmethod
    def _validate_bounds(bounds):
        if len(bounds) != 4:
            raise ValueError("Bounds must be (min_lon, min_lat, max_lon, max_lat) in EPSG:4326.")
        min_lon, min_lat, max_lon, max_lat = map(float, bounds)
        if not all(math.isfinite(value) for value in (min_lon, min_lat, max_lon, max_lat)):
            raise ValueError("OSM bounds must contain finite coordinates.")
        if not (-180 <= min_lon < max_lon <= 180 and -90 <= min_lat < max_lat <= 90):
            raise ValueError("Bounds must be a non-empty WGS84 bounding box.")
        return min_lon, min_lat, max_lon, max_lat

    def _cache_key(self, kind, options):
        cache_parameters = {
            "kind": kind,
            "bounds": [round(value, 8) for value in self.bounds],
            "options": options,
        }
        digest = hashlib.sha256(
            json.dumps(cache_parameters, sort_keys=True).encode("utf-8")
        ).hexdigest()[:24]
        return digest

    def _is_cache_fresh(self, path):
        return path.exists() and time.time() - path.stat().st_mtime <= self.cache_ttl_seconds

    def _graph_cache_path(self):
        cache_key = self._cache_key(
            "road-network",
            {"network_type": NETWORK_TYPE, "retain_all": True, "truncate_by_edge": True},
        )
        return self.cache_dir / f"roads-{cache_key}.graphml", cache_key

    def _feature_cache_path(self):
        cache_key = self._cache_key(
            "critical-infrastructure",
            {"tags": CRITICAL_TAGS},
        )
        return self.cache_dir / f"infrastructure-{cache_key}.geojson", cache_key

    @staticmethod
    def _download_graph(bounds):
        graph_from_bbox = ox.graph_from_bbox
        parameters = inspect.signature(graph_from_bbox).parameters
        if "bbox" in parameters:
            return graph_from_bbox(
                bounds,
                network_type=NETWORK_TYPE,
                retain_all=True,
                truncate_by_edge=True,
            )

        # OSMnx 1.x accepted north, south, east, west as separate arguments.
        min_lon, min_lat, max_lon, max_lat = bounds
        return graph_from_bbox(
            max_lat,
            min_lat,
            max_lon,
            min_lon,
            network_type=NETWORK_TYPE,
            retain_all=True,
            truncate_by_edge=True,
        )

    def _read_graph_cache(self, path, cache_key):
        graph = ox.load_graphml(path)
        if graph.graph.get("disaster_cache_key") != cache_key:
            raise ValueError("Cached road graph metadata does not match the requested bounding box.")
        if graph.number_of_nodes() == 0 or graph.number_of_edges() == 0:
            raise ValueError("Cached road graph is empty.")
        return graph

    def _write_graph_cache(self, graph, path, cache_key):
        graph.graph["disaster_cache_key"] = cache_key
        with tempfile.NamedTemporaryFile(
            prefix=f"{path.stem}-",
            suffix=".graphml",
            dir=self.cache_dir,
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
        try:
            ox.save_graphml(graph, temp_path)
            os.replace(temp_path, path)
        finally:
            temp_path.unlink(missing_ok=True)

    def _load_graph(self):
        path, cache_key = self._graph_cache_path()
        stale_graph = None
        if path.exists():
            try:
                cached_graph = self._read_graph_cache(path, cache_key)
                if self._is_cache_fresh(path):
                    logger.info("Using cached OSM road graph: %s", path)
                    return cached_graph, "cache"
                stale_graph = cached_graph
                logger.info("OSM road graph cache expired; refreshing from OpenStreetMap.")
            except Exception:
                logger.warning("Ignoring invalid OSM graph cache %s.", path, exc_info=True)

        try:
            logger.info("Downloading OSM driving graph for bbox %s.", self.bounds)
            graph = self._download_graph(self.bounds)
            if graph.number_of_nodes() == 0 or graph.number_of_edges() == 0:
                raise ValueError(f"No drivable roads found within bbox {self.bounds}.")
            graph.graph["disaster_cache_key"] = cache_key
            self._write_graph_cache(graph, path, cache_key)
            return graph, "download"
        except Exception:
            if stale_graph is None:
                raise
            logger.exception(
                "OSM refresh failed; continuing with stale road graph cache %s.",
                path,
            )
            return stale_graph, "stale-cache"

    @staticmethod
    def _download_critical_infrastructure(bounds):
        features_from_bbox = ox.features_from_bbox
        parameters = inspect.signature(features_from_bbox).parameters
        tags = {tag: True for tag in CRITICAL_TAGS}
        if "bbox" in parameters:
            features = features_from_bbox(bounds, tags)
        else:
            min_lon, min_lat, max_lon, max_lat = bounds
            features = features_from_bbox(max_lat, min_lat, max_lon, min_lon, tags)
        if features.crs is None and not features.empty:
            raise ValueError("Downloaded critical-infrastructure features have no CRS.")
        if features.crs is not None:
            features = features.to_crs(4326)
        return features

    def _read_infrastructure_cache(self, path, cache_key):
        with path.open(encoding="utf-8") as cache_file:
            payload = json.load(cache_file)
        if payload.get("cache_key") != cache_key:
            raise ValueError("Cached infrastructure metadata does not match the requested bounding box.")
        features = payload.get("features")
        if not isinstance(features, list):
            raise ValueError("Cached infrastructure features are invalid.")
        if features:
            return gpd.GeoDataFrame.from_features(features, crs="EPSG:4326")
        return gpd.GeoDataFrame(
            columns=[*CRITICAL_TAGS, "name", "geometry"],
            geometry="geometry",
            crs="EPSG:4326",
        )

    def _write_infrastructure_cache(self, features, path, cache_key):
        payload = {"cache_key": cache_key, "features": json.loads(features.to_json())["features"]}
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            prefix=f"{path.stem}-",
            suffix=".geojson",
            dir=self.cache_dir,
            delete=False,
        ) as temp_file:
            temp_path = Path(temp_file.name)
            json.dump(payload, temp_file)
        try:
            os.replace(temp_path, path)
        finally:
            temp_path.unlink(missing_ok=True)

    def _load_critical_infrastructure(self):
        path, cache_key = self._feature_cache_path()
        stale_features = None
        if path.exists():
            try:
                cached_features = self._read_infrastructure_cache(path, cache_key)
                if self._is_cache_fresh(path):
                    logger.info("Using cached OSM critical infrastructure: %s", path)
                    return cached_features, "cache"
                stale_features = cached_features
                logger.info("OSM infrastructure cache expired; refreshing from OpenStreetMap.")
            except Exception:
                logger.warning("Ignoring invalid OSM infrastructure cache %s.", path, exc_info=True)

        try:
            logger.info("Downloading OSM critical infrastructure for bbox %s.", self.bounds)
            features = self._download_critical_infrastructure(self.bounds)
            self._write_infrastructure_cache(features, path, cache_key)
            return features, "download"
        except Exception:
            if stale_features is None:
                logger.exception(
                    "OSM critical-infrastructure download failed; continuing without facility data."
                )
                return (
                    gpd.GeoDataFrame(
                        columns=[*CRITICAL_TAGS, "name", "geometry"],
                        geometry="geometry",
                        crs="EPSG:4326",
                    ),
                    "unavailable",
                )
            logger.exception(
                "OSM infrastructure refresh failed; continuing with stale cache %s.",
                path,
            )
            return stale_features, "stale-cache"

    def calculate_route(self, origin_latlon: list[float], dest_latlon: list[float]):
        """Find a route that excludes blocked edges and follows road geometries."""
        try:
            graph_crs = CRS.from_user_input(self.graph.graph.get("crs", "EPSG:4326"))
            to_graph = Transformer.from_crs("EPSG:4326", graph_crs, always_xy=True)
            origin_x, origin_y = to_graph.transform(origin_latlon[1], origin_latlon[0])
            destination_x, destination_y = to_graph.transform(dest_latlon[1], dest_latlon[0])
            origin_node = ox.distance.nearest_nodes(self.graph, origin_x, origin_y)
            destination_node = ox.distance.nearest_nodes(self.graph, destination_x, destination_y)

            safe_graph = self.graph.copy()
            safe_graph.remove_edges_from(
                (u, v, key)
                for u, v, key, data in self.graph.edges(keys=True, data=True)
                if data.get("is_blocked", False)
                or not math.isfinite(float(data.get("adjusted_weight", data.get("length", math.inf))))
            )
            route_nodes = nx.shortest_path(
                safe_graph,
                origin_node,
                destination_node,
                weight="adjusted_weight",
            )
        except (nx.NetworkXNoPath, nx.NodeNotFound, ValueError, TypeError) as error:
            return {"status": "FAILED", "reason": f"No safe path found: {error}"}

        to_wgs84 = Transformer.from_crs(graph_crs, "EPSG:4326", always_xy=True)
        route_coordinates = []
        distance_m = 0.0
        route_cost = 0.0
        for u, v in zip(route_nodes, route_nodes[1:]):
            edge_options = self.graph.get_edge_data(u, v)
            safe_edges = [
                data for data in edge_options.values()
                if not data.get("is_blocked", False)
                and math.isfinite(float(data.get("adjusted_weight", data.get("length", math.inf))))
            ]
            if not safe_edges:
                return {"status": "FAILED", "reason": "No safe road segment found for the selected route."}

            edge = min(safe_edges, key=lambda data: float(data.get("adjusted_weight", math.inf)))
            distance_m += float(edge.get("length", 0.0))
            route_cost += float(edge.get("adjusted_weight", edge.get("length", 0.0)))
            start_node = (float(self.graph.nodes[u]["x"]), float(self.graph.nodes[u]["y"]))
            end_node = (float(self.graph.nodes[v]["x"]), float(self.graph.nodes[v]["y"]))
            geometry = edge.get("geometry")
            coordinates = list(geometry.coords) if geometry is not None else [start_node, end_node]
            coordinates = [(float(point[0]), float(point[1])) for point in coordinates]

            if Point(coordinates[-1]).distance(Point(start_node)) < Point(coordinates[0]).distance(Point(start_node)):
                coordinates.reverse()

            if route_coordinates and Point(route_coordinates[-1]).distance(Point(coordinates[0])) < 1e-8:
                coordinates = coordinates[1:]
            route_coordinates.extend(coordinates)

        if not route_nodes:
            return {"status": "FAILED", "reason": "No safe path found."}
        if not route_coordinates:
            route_coordinates = [
                (float(self.graph.nodes[route_nodes[0]]["x"]), float(self.graph.nodes[route_nodes[0]]["y"]))
            ]

        geographic_coordinates = [list(to_wgs84.transform(x, y)) for x, y in route_coordinates]
        return {
            "status": "SUCCESS",
            "nodes_count": len(route_nodes),
            "distance_m": distance_m,
            "route_cost": route_cost,
            "geometry": {"type": "LineString", "coordinates": geographic_coordinates},
        }
