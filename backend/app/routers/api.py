import json
import logging
import math
import os
from pathlib import Path
from threading import RLock
from datetime import datetime, timezone
from uuid import uuid4
import folium
import geopandas as gpd
import osmnx as ox
from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import FileResponse, HTMLResponse
from pydantic import BaseModel, field_validator
from shapely.geometry import mapping

from app.gis.raster_parser import classify_building_footprints, parse_damage_geotiff
from app.gis.spatial_analytics import (
    aggregate_damage_grid,
    apply_infrastructure_criticality,
    compute_debris_scatter,
    compute_network_isolation,
)
from app.routing.router import DisasterRouter
from app.routing.spatial_integration import apply_risk_aware_penalties

router = APIRouter()
logger = logging.getLogger(__name__)
BACKEND_DIR = Path(__file__).resolve().parents[2]
_app_state_lock = RLock()

# Temporary in-memory storage for victim SOS requests.
# Requests remain available until the backend process is restarted.
_sos_requests = []
_sos_requests_lock = RLock()

# Demo rescuers for the current project demonstration.
# Replace these with authenticated user records in the production version.
_DEMO_RESCUERS = [
    {
        "id": "RESCUER-001",
        "name": "Rescuer 1",
        "role": "Rescue Team",
    },
]


class SOSAcceptRequest(BaseModel):
    rescuer_id: str
# Global state references
app_state = {
    "router": None,
    "damage_gdf": None,
    "buildings_gdf": None,
    "critical_infrastructure_gdf": None,
    "map_center": [0.0, 0.0]
}

def init_state(
    router_inst,
    damage_gdf_inst,
    center_coords,
    buildings_gdf_inst=None,
    critical_infrastructure_gdf_inst=None,
):
    with _app_state_lock:
        app_state.update({
            "router": router_inst,
            "damage_gdf": damage_gdf_inst,
            "buildings_gdf": buildings_gdf_inst,
            "critical_infrastructure_gdf": critical_infrastructure_gdf_inst,
            "map_center": center_coords,
        })


def _state_snapshot():
    with _app_state_lock:
        return app_state.copy()


def _resolve_damage_raster_path(tif_path: str) -> Path:
    allowed_dir = Path(
        os.environ.get("DAMAGE_RASTER_DIR", BACKEND_DIR / "data")
    ).expanduser().resolve()
    requested_path = Path(tif_path).expanduser()
    resolved_path = (
        requested_path if requested_path.is_absolute() else allowed_dir / requested_path
    ).resolve()

    if resolved_path.suffix.lower() not in {".tif", ".tiff"}:
        raise HTTPException(status_code=400, detail="tif_path must refer to a .tif or .tiff file.")
    try:
        resolved_path.relative_to(allowed_dir)
    except ValueError as error:
        raise HTTPException(
            status_code=400,
            detail="tif_path must be inside the configured damage raster directory.",
        ) from error
    if not resolved_path.is_file():
        raise HTTPException(status_code=404, detail="Damage GeoTIFF file was not found.")
    return resolved_path

# ==========================================
# PRODUCTION DYNAMIC DASHBOARD STATS
# ==========================================

@router.get("/api/v1/dashboard/stats")
def get_dashboard_stats():
    """Dynamically calculates counts from active ML tensors and graph nodes"""
    state = _state_snapshot()
    damage_gdf = state.get("damage_gdf")
    buildings_gdf = state.get("buildings_gdf")
    router_inst = state.get("router")
    
    damaged_classes = ["damaged", "minor-damage", "major-damage", "destroyed"]
    severe_classes = ["major-damage", "destroyed"]
    affected_buildings = 0
    severe_damage_count = 0
    if buildings_gdf is not None:
        affected_buildings = int(buildings_gdf["damage_class"].isin(damaged_classes).sum())
        severe_damage_count = int(buildings_gdf["damage_class"].isin(severe_classes).sum())
    elif damage_gdf is not None:
        affected_buildings = int(damage_gdf["damage_class"].isin(damaged_classes).sum())
        severe_damage_count = int(damage_gdf["damage_class"].isin(severe_classes).sum())
    
    # Count actual blocked edges in the routing matrix
    blocked_roads = 0
    if router_inst and hasattr(router_inst, 'graph'):
        blocked_roads = sum(1 for u, v, k, d in router_inst.graph.edges(keys=True, data=True) if d.get("is_blocked", False))

    return {
        "active_disasters": 1,                              # Active loaded TIFF region
        "buildings_affected": affected_buildings,
        "severe_damage_count": severe_damage_count,
        "blocked_road_segments": blocked_roads,             # Dynamically evaluated via spatial penalties
        "rescue_missions": max(1, severe_damage_count // 2) # Dynamic mission allocation count
    }

@router.get("/api/v1/assessments")
def get_assessment_requests():
    state = _state_snapshot()
    return [
        {
            "id": "ASSESS-GOALPARA-01", 
            "type": "Flood Damage Assessment", 
            "region": "Goalpara, Assam", 
            "status": "Processed & Verified",
            "total_polygons": len(state["damage_gdf"]) if state["damage_gdf"] is not None else 0
        }
    ]

@router.get("/api/v1/missions/priority")
def get_priority_mission():
    distance = "N/A"
    est_time = "N/A"

    return {
        "mission_id": "RES-GOALPARA-01",
        "priority": "HIGH PRIORITY",
        "location": "Goalpara Flood Zone Sector A",
        "building_damage": "Severe Inundation",
        "road_condition": "Awaiting route calculation",
        "distance_km": distance,
        "est_travel_time": est_time
    }

# ==========================================
# ROUTING & MAP ENDPOINTS
# ==========================================

class RouteRequest(BaseModel):
    origin: list[float]      # [latitude, longitude]
    destination: list[float] # [latitude, longitude]


class ReloadDamageMapRequest(BaseModel):
    tif_path: str


class NearestHospitalRequest(BaseModel):
    current_location: tuple[float, float]

    @field_validator("current_location")
    @classmethod
    def validate_current_location(cls, value):
        return _validate_latlon(value, "current_location")


class SosDispatchRequest(BaseModel):
    victim_location: tuple[float, float]
    responder_base: tuple[float, float]

    @field_validator("victim_location", "responder_base")
    @classmethod
    def validate_coordinates(cls, value, info):
        return _validate_latlon(value, info.field_name)




class SOSRequestCreate(BaseModel):
    victim_name: str = "Anonymous"
    emergency_type: str = "General Emergency"
    description: str = ""
    victim_location: tuple[float, float]

    @field_validator("victim_location")
    @classmethod
    def validate_victim_location(cls, value):
        return _validate_latlon(value, "victim_location")

    @field_validator("victim_name", "emergency_type")
    @classmethod
    def validate_required_text(cls, value, info):
        cleaned_value = value.strip()
        if not cleaned_value:
            raise ValueError(f"{info.field_name} cannot be empty.")
        return cleaned_value



def _validate_latlon(value, field_name):
    latitude, longitude = value
    if not math.isfinite(latitude) or not math.isfinite(longitude):
        raise ValueError(f"{field_name} coordinates must be finite numbers.")
    if not -90 <= latitude <= 90:
        raise ValueError(f"{field_name} latitude must be between -90 and 90.")
    if not -180 <= longitude <= 180:
        raise ValueError(f"{field_name} longitude must be between -180 and 180.")
    return value


def _normalized_tag_values(value):
    if isinstance(value, dict):
        values = value.values()
    elif isinstance(value, (tuple, list, set)):
        values = value
    elif value is None:
        return set()
    else:
        values = str(value).split(";")
    return {
        str(item).strip().lower()
        for raw_item in values
        for item in (raw_item if isinstance(raw_item, (tuple, list, set)) else [raw_item])
        if item is not None and str(item).strip().lower() not in {"", "nan", "none", "<na>"}
    }


def _hospital_or_shelter_destinations(critical_infrastructure):
    if critical_infrastructure is None or critical_infrastructure.empty:
        return []

    facilities = []
    for row_index, row in critical_infrastructure.iterrows():
        tags = {
            key: _normalized_tag_values(row.get(key))
            for key in ("amenity", "emergency", "healthcare", "social_facility")
        }
        raw_tags = row.get("tags")
        if isinstance(raw_tags, str):
            try:
                raw_tags = json.loads(raw_tags)
            except json.JSONDecodeError:
                raw_tags = {}
        if isinstance(raw_tags, dict):
            for key in tags:
                tags[key].update(_normalized_tag_values(raw_tags.get(key)))

        shelter = bool(
            tags["amenity"] & {"shelter", "shelter_type"}
            or tags["emergency"] & {"shelter", "evacuation_shelter", "assembly_point"}
            or tags["social_facility"] & {"shelter", "homeless_shelter"}
        )
        hospital = bool(
            tags["amenity"] & {"hospital", "clinic", "doctors"}
            or tags["healthcare"] & {"hospital", "clinic", "doctor", "doctors"}
        )
        if not (shelter or hospital):
            continue

        geometry = row.geometry
        if geometry is None or geometry.is_empty:
            continue
        point = gpd.GeoSeries([geometry], crs=critical_infrastructure.crs).to_crs(4326).iloc[0].representative_point()
        name = row.get("name")
        if name is None or str(name).strip().lower() in {"", "nan", "none", "<na>"}:
            name = f"{'Shelter' if shelter else 'Hospital'} {row_index}"
        facility_id = row.get("osmid", row.get("id", row_index))
        facilities.append(
            {
                "id": str(facility_id),
                "name": str(name),
                "type": "shelter" if shelter else "hospital",
                "location": [float(point.y), float(point.x)],
            }
        )
    return facilities


def _blocked_road_count(router_inst):
    return sum(
        1
        for _, _, _, data in router_inst.graph.edges(keys=True, data=True)
        if data.get("is_blocked", False)
        or not math.isfinite(float(data.get("adjusted_weight", data.get("length", math.inf))))
    )


@router.post("/api/v1/reload-damage-map")
def reload_damage_map(req: ReloadDamageMapRequest):
    tif_path = _resolve_damage_raster_path(req.tif_path)
    try:
        damage_gdf = parse_damage_geotiff(str(tif_path))
        if damage_gdf.empty:
            raise ValueError("The GeoTIFF contains no classified damage features.")
        if damage_gdf.crs is None:
            raise ValueError("The parsed damage layer has no coordinate reference system.")
        bounds = tuple(float(value) for value in damage_gdf.total_bounds)
        if len(bounds) != 4 or not all(math.isfinite(value) for value in bounds):
            raise ValueError("The parsed damage layer has invalid geographic bounds.")
    except Exception as error:
        logger.exception("Unable to parse damage GeoTIFF %s.", tif_path.name)
        raise HTTPException(
            status_code=422,
            detail="Unable to parse the damage GeoTIFF or extract valid map bounds.",
        ) from error

    buildings_path = Path(
        os.environ.get(
            "OVERTURE_BUILDINGS_PATH",
            BACKEND_DIR / "data" / "overture_buildings.geojson",
        )
    ).expanduser()
    try:
        buildings_gdf = (
            classify_building_footprints(str(buildings_path), damage_gdf)
            if buildings_path.is_file()
            else None
        )
    except Exception as error:
        logger.exception("Unable to classify building footprints against reloaded damage.")
        raise HTTPException(
            status_code=422,
            detail="Unable to classify building footprints for the new damage map.",
        ) from error

    try:
        router_inst = DisasterRouter(
            bounds=bounds,
            cache_dir=os.environ.get(
                "OSMNX_CACHE_DIR",
                str(BACKEND_DIR / "cache" / "osmnx"),
            ),
            cache_ttl_hours=float(os.environ.get("OSMNX_CACHE_TTL_HOURS", "24")),
        )
    except Exception as error:
        logger.exception("Unable to load the road network for reloaded damage bounds %s.", bounds)
        raise HTTPException(
            status_code=503,
            detail="Unable to load an OpenStreetMap road network for the new damage area.",
        ) from error

    try:
        blocked_road_segments = apply_risk_aware_penalties(router_inst, damage_gdf)
    except Exception as error:
        logger.exception("Unable to apply road-risk penalties for reloaded damage map.")
        raise HTTPException(
            status_code=422,
            detail="Unable to apply road-risk analysis to the new damage map.",
        ) from error

    min_lon, min_lat, max_lon, max_lat = bounds
    map_center = [(min_lat + max_lat) / 2, (min_lon + max_lon) / 2]
    init_state(
        router_inst,
        damage_gdf,
        map_center,
        buildings_gdf,
        router_inst.critical_infrastructure,
    )
    logger.info(
        "Reloaded damage map %s: %s features, %s blocked road segments.",
        tif_path.name,
        len(damage_gdf),
        blocked_road_segments,
    )
    return {
        "status": "SUCCESS",
        "message": "Damage map and risk-aware road network reloaded.",
        "tif_filename": tif_path.name,
        "processed_features": len(damage_gdf),
        "blocked_road_segments": blocked_road_segments,
        "bounds": list(bounds),
        "map_center": map_center,
    }


@router.post("/api/v1/routing/calculate")
def compute_responder_route(req: RouteRequest):
    router_inst = _state_snapshot().get("router")
    if router_inst is None:
        raise HTTPException(status_code=500, detail="Router not initialized.")
    
    # Pass user-supplied coordinates directly to the router
    result = router_inst.calculate_route(req.origin, req.destination)
    if result["status"] == "FAILED":
        raise HTTPException(status_code=400, detail=f"Routing failed: {result['reason']}")
    return result


@router.post("/api/v1/routing/nearest-hospital")
def route_to_nearest_hospital(req: NearestHospitalRequest):
    state = _state_snapshot()
    router_inst = state.get("router")
    if router_inst is None or not hasattr(router_inst, "graph"):
        raise HTTPException(status_code=503, detail="Router not initialized.")

    facilities = _hospital_or_shelter_destinations(
        state.get("critical_infrastructure_gdf")
    )
    if not facilities:
        raise HTTPException(
            status_code=503,
            detail="No hospital or shelter destinations are available in the loaded OpenStreetMap data.",
        )

    reachable = []
    unreachable_count = 0
    for facility in facilities:
        route = router_inst.calculate_route(
            list(req.current_location),
            facility["location"],
        )
        if route.get("status") != "SUCCESS":
            unreachable_count += 1
            continue
        reachable.append(
            {
                "facility": facility,
                "distance_m": float(route.get("distance_m", math.inf)),
                "route_cost": float(route.get("route_cost", math.inf)),
                "geometry": route["geometry"],
                "nodes_count": route.get("nodes_count"),
            }
        )

    if not reachable:
        return {
            "status": "CRITICAL_ISOLATION",
            "message": "No hospital or shelter is reachable from the current location using unblocked roads.",
            "current_location": list(req.current_location),
            "facilities_considered": len(facilities),
            "unreachable_facilities": unreachable_count,
            "blocked_road_segments": _blocked_road_count(router_inst),
        }

    reachable.sort(key=lambda result: (result["distance_m"], result["route_cost"]))
    best = reachable[0]
    return {
        "status": "SUCCESS",
        "message": f"Safe route found to the nearest reachable {best['facility']['type']}.",
        "facility": best["facility"],
        "current_location": list(req.current_location),
        "distance_m": best["distance_m"],
        "route_cost": best["route_cost"],
        "nodes_count": best["nodes_count"],
        "geometry": best["geometry"],
        "reachable_facilities": [
            {
                "facility": result["facility"],
                "distance_m": result["distance_m"],
                "route_cost": result["route_cost"],
            }
            for result in reachable[:3]
        ],
        "facilities_considered": len(facilities),
        "unreachable_facilities": unreachable_count,
        "blocked_road_segments": _blocked_road_count(router_inst),
    }


@router.post("/api/v1/missions/sos-dispatch")
def dispatch_sos_mission(req: SosDispatchRequest):
    router_inst = _state_snapshot().get("router")
    if router_inst is None or not hasattr(router_inst, "graph"):
        raise HTTPException(status_code=503, detail="Router not initialized.")

    route = router_inst.calculate_route(
        list(req.responder_base),
        list(req.victim_location),
    )
    if route.get("status") != "SUCCESS":
        return {
            "status": "CRITICAL_ISOLATION",
            "message": "The victim is isolated from this responder base by blocked roads; no safe rescue route exists.",
            "responder_base": list(req.responder_base),
            "victim_location": list(req.victim_location),
            "route_reason": route.get("reason", "No safe path found."),
            "blocked_road_segments": _blocked_road_count(router_inst),
            "geometry": None,
        }

    return {
        "status": "ROUTE_READY",
        "message": "A safe rescue route avoiding blocked roads is available.",
        "responder_base": list(req.responder_base),
        "victim_location": list(req.victim_location),
        "distance_m": float(route.get("distance_m", 0.0)),
        "route_cost": float(route.get("route_cost", 0.0)),
        "nodes_count": route.get("nodes_count"),
        "geometry": route["geometry"],
        "blocked_road_segments": _blocked_road_count(router_inst),
    }



# ==========================================
# VICTIM SOS REGISTRATION & RETRIEVAL
# ==========================================

@router.post("/api/v1/sos-requests", status_code=201)
@router.post("/api/v1/sos-requests", status_code=201)
def create_sos_request(req: SOSRequestCreate):
    """Register a victim SOS request for the administrator dashboard."""

    request_data = {
        "id": str(uuid4()),
        "victim_name": req.victim_name,
        "emergency_type": req.emergency_type,
        "description": req.description.strip(),
        "victim_location": [
            float(req.victim_location[0]),
            float(req.victim_location[1]),
        ],
        "status": "PENDING",
        "assigned_rescuer_id": None,
        "assigned_rescuer_name": None,
        "assigned_at": None,
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    with _sos_requests_lock:
        _sos_requests.append(request_data.copy())

    return {
        "success": True,
        "message": "SOS request registered successfully.",
        "request": request_data,
    }

        
    with _sos_requests_lock:
        _sos_requests.append(request_data.copy())

    return {
        "success": True,
        "message": "SOS request registered successfully.",
        "request": request_data,
    }


@router.get("/api/v1/sos-requests")
def get_sos_requests():
    """Return registered SOS requests, newest first."""

    with _sos_requests_lock:
        requests_snapshot = [
            item.copy() for item in reversed(_sos_requests)
        ]

    return {
        "success": True,
        "count": len(requests_snapshot),
        "requests": requests_snapshot,
    }

# ==========================================
# RESCUER SOS VISIBILITY & ACCEPTANCE
# ==========================================

@router.get("/api/v1/rescuers")
def get_demo_rescuers():
    """Return available demo rescuers."""
    return {
        "success": True,
        "rescuers": _DEMO_RESCUERS,
    }


@router.get("/api/v1/rescuers/{rescuer_id}/sos-requests")
def get_rescuer_sos_requests(rescuer_id: str):
    """Return all SOS requests visible to a rescuer."""
    valid_ids = {rescuer["id"] for rescuer in _DEMO_RESCUERS}

    if rescuer_id not in valid_ids:
        raise HTTPException(status_code=404, detail="Rescuer not found.")

    with _sos_requests_lock:
        requests_snapshot = [
            item.copy() for item in reversed(_sos_requests)
        ]

    return {
        "success": True,
        "rescuer_id": rescuer_id,
        "count": len(requests_snapshot),
        "requests": requests_snapshot,
    }


@router.post("/api/v1/sos-requests/{request_id}/accept")
def accept_sos_request(
    request_id: str,
    req: SOSAcceptRequest,
):
    """Assign a pending SOS to the first rescuer who accepts it."""
    rescuer = next(
        (
            item for item in _DEMO_RESCUERS
            if item["id"] == req.rescuer_id
        ),
        None,
    )

    if rescuer is None:
        raise HTTPException(
            status_code=404,
            detail="Rescuer not found.",
        )

    with _sos_requests_lock:
        sos_request = next(
            (
                item for item in _sos_requests
                if item["id"] == request_id
            ),
            None,
        )

        if sos_request is None:
            raise HTTPException(
                status_code=404,
                detail="SOS request not found.",
            )

        if sos_request["status"] != "PENDING":
            raise HTTPException(
                status_code=409,
                detail="This SOS has already been accepted or is no longer pending.",
            )

        sos_request["status"] = "ASSIGNED"
        sos_request["assigned_rescuer_id"] = rescuer["id"]
        sos_request["assigned_rescuer_name"] = rescuer["name"]
        sos_request["assigned_at"] = datetime.now(timezone.utc).isoformat()

        updated_request = sos_request.copy()

    return {
        "success": True,
        "message": "SOS successfully accepted and assigned to you.",
        "request": updated_request,
    }


@router.get("/api/v1/demo/map", response_class=HTMLResponse)
def get_interactive_demo_map():
    state = _state_snapshot()
    if state["damage_gdf"] is None:
        raise HTTPException(status_code=500, detail="Map initializing.")

    m = folium.Map(location=state["map_center"], zoom_start=17, tiles="OpenStreetMap")
    buildings_gdf = state.get("buildings_gdf")
    map_gdf = buildings_gdf if buildings_gdf is not None else state["damage_gdf"]

    def style_func(feature):
        damage_class = feature["properties"].get("damage_class", "unclassified")
        colors = {
            "intact": "#22c55e",
            "damaged": "#f59e0b",
            "minor-damage": "#f59e0b",
            "major-damage": "#f97316",
            "destroyed": "#dc2626",
            "unclassified": "#94a3b8",
        }
        color = colors.get(damage_class, colors["unclassified"])
        return {"fillColor": color, "color": "#334155", "weight": 1, "fillOpacity": 0.7}

    folium.GeoJson(
        map_gdf.to_crs(4326),
        style_function=style_func,
    ).add_to(m)

    m.get_root().html.add_child(folium.Element('''
    <div style="position: fixed; bottom: 50px; left: 50px; background: white; padding: 10px; border: 2px solid grey; z-index: 9999;">
        <b>Building damage</b><br>
        <i style="background:#22c55e; width:10px; height:10px; display:inline-block;"></i> Intact<br>
        <i style="background:#f59e0b; width:10px; height:10px; display:inline-block;"></i> Damaged<br>
        <i style="background:#f97316; width:10px; height:10px; display:inline-block;"></i> Major damage<br>
        <i style="background:#dc2626; width:10px; height:10px; display:inline-block;"></i> Destroyed<br>
        <i style="background:#94a3b8; width:10px; height:10px; display:inline-block;"></i> No prediction
    </div>'''))

    return HTMLResponse(content=m.get_root().render(), status_code=200)
@router.get("/api/v1/map/geojson")
def get_map_geojson():
    state = _state_snapshot()
    damage_gdf = state.get("damage_gdf")
    buildings_gdf = state.get("buildings_gdf")
    router_inst = state.get("router")
    
    if damage_gdf is None:
        raise HTTPException(status_code=500, detail="Data initializing.")

    # Prefer real building footprints; use raster polygons if footprints are unavailable.
    map_gdf = buildings_gdf if buildings_gdf is not None else damage_gdf
    columns = ["damage_class", "geometry"] if "damage_class" in map_gdf.columns else ["geometry"]
    damage_geojson = json.loads(map_gdf[columns].to_crs(4326).to_json())
    features = damage_geojson["features"]
    for feature in features:
        feature["properties"]["type"] = "building" if buildings_gdf is not None else "damage"

    # Export roads in GeoJSON's required longitude/latitude coordinate order.
    if router_inst and hasattr(router_inst, 'graph'):
        edge_gdf = ox.graph_to_gdfs(router_inst.graph, nodes=False, fill_edge_geometry=True)
        graph_crs = edge_gdf.crs or router_inst.graph.graph.get("crs")
        if graph_crs is None:
            raise HTTPException(status_code=500, detail="Road graph has no coordinate reference system.")
        edge_gdf = edge_gdf.set_crs(graph_crs, allow_override=True).to_crs(4326)
        for edge_index, row in edge_gdf.iterrows():
            u, v, key = edge_index
            edge_data = router_inst.graph[u][v][key]
            features.append({
                "type": "Feature",
                "properties": {
                    "type": "road",
                    "is_blocked": edge_data.get("is_blocked", False),
                    "risk_level": edge_data.get("risk_level", "low"),
                    "highway": edge_data.get("highway", "road"),
                },
                "geometry": mapping(row.geometry),
            })

    return {
        "type": "FeatureCollection",
        "features": features
    }


@router.get("/api/v1/analytics/enriched-map")
def get_enriched_map(
    debris_base_radius_m: float = Query(default=30.0, gt=0.0, le=100.0),
    debris_probability_threshold: float = Query(default=0.25, ge=0.0, le=1.0),
    grid_cell_size_m: float = Query(default=100.0, gt=0.0, le=10000.0),
    heavy_excavation_destroyed_ratio: float = Query(default=0.25, ge=0.0, le=1.0),
    minimum_destroyed_buildings: int = Query(default=3, ge=1),
):
    """Return buildings, roads, debris buffers, and cell-level response metrics."""
    state = _state_snapshot()
    damage_gdf = state.get("damage_gdf")
    router_inst = state.get("router")
    if damage_gdf is None:
        raise HTTPException(status_code=503, detail="Damage map is not initialized.")
    if router_inst is None or not hasattr(router_inst, "graph"):
        raise HTTPException(status_code=503, detail="Road network is not initialized.")
    buildings = state.get("buildings_gdf")
    buildings_are_footprints = buildings is not None
    buildings = buildings if buildings_are_footprints else damage_gdf
    critical = state.get("critical_infrastructure_gdf")
    graph = router_inst.graph

    road_gdf = ox.graph_to_gdfs(graph, nodes=False, fill_edge_geometry=True)
    graph_crs = road_gdf.crs or graph.graph.get("crs")
    if graph_crs is None:
        raise HTTPException(status_code=500, detail="Road network has no coordinate reference system.")
    road_gdf = road_gdf.set_crs(graph_crs, allow_override=True)
    road_ids = [f"{u}:{v}:{key}" for u, v, key in road_gdf.index]
    road_gdf["road_id"] = road_ids
    for column, default in (
        ("is_blocked", False),
        ("risk_level", "low"),
    ):
        road_gdf[column] = [
            graph[u][v][key].get(column, default)
            for u, v, key in road_gdf.index
        ]

    destroyed = buildings[buildings["damage_class"] == "destroyed"]
    debris_roads, debris_buffers = compute_debris_scatter(
        destroyed,
        road_gdf,
        base_radius_m=debris_base_radius_m,
        probability_threshold=debris_probability_threshold,
    )
    buildings, road_gdf = apply_infrastructure_criticality(
        buildings,
        debris_roads,
        critical,
    )
    buildings = compute_network_isolation(buildings, critical, graph)
    grid_gdf, buildings = aggregate_damage_grid(
        buildings,
        cell_size_m=grid_cell_size_m,
        heavy_excavation_destroyed_ratio=heavy_excavation_destroyed_ratio,
        minimum_destroyed_buildings=minimum_destroyed_buildings,
    )

    features = []
    data_availability = {
        "building_footprints": buildings_are_footprints,
        "critical_infrastructure": critical is not None and not critical.empty,
        "destroyed_building_labels": bool(
            buildings["damage_class"].eq("destroyed").any()
        ) if "damage_class" in buildings else False,
        "damage_classification_note": (
            "The current raster distinguishes intact from generic damaged pixels; "
            "it does not identify destroyed buildings separately."
            if "damage_class" in buildings and "destroyed" not in set(buildings["damage_class"])
            else None
        ),
        "road_network": True,
    }
    analytics_config = {
        "debris_base_radius_m": debris_base_radius_m,
        "debris_probability_threshold": debris_probability_threshold,
        "grid_cell_size_m": grid_cell_size_m,
        "heavy_excavation_destroyed_ratio": heavy_excavation_destroyed_ratio,
        "minimum_destroyed_buildings": minimum_destroyed_buildings,
        "debris_probability_model": "exp(-road_distance_m / estimated_scatter_radius_m)",
        "debris_probability_is_calibrated": False,
    }

    def append_features(frame, feature_type, columns):
        if frame.empty:
            return
        available_columns = [column for column in columns if column in frame.columns]
        geojson = json.loads(frame.to_crs(4326).to_json())
        for feature in geojson["features"]:
            feature["properties"] = {
                key: value
                for key, value in feature["properties"].items()
                if key in available_columns
            }
            feature["properties"]["type"] = feature_type
            feature["properties"]["analytics_config"] = analytics_config
            feature["properties"]["data_availability"] = data_availability
            features.append(feature)

    append_features(
        buildings,
        "building" if buildings_are_footprints else "damage_region",
        [
            "damage_class",
            "damage_severity_weight",
            "criticality_weight",
            "severity_multiplier",
            "critical_infrastructure_types",
            "criticality_data_available",
            "nearest_critical_node",
            "isolation_distance_m",
            "isolation_index",
            "isolation_status",
            "grid_cell_id",
            "intact_building_count",
            "destroyed_building_count",
            "intact_to_destroyed_ratio",
            "destroyed_building_ratio",
            "heavy_excavation_recommended",
        ],
    )
    append_features(
        road_gdf,
        "road",
        [
            "road_id",
            "is_blocked",
            "risk_level",
            "debris_blockage_probability",
            "debris_blocked_probabilistically",
            "debris_source_id",
            "criticality_weight",
            "severity_multiplier",
            "critical_infrastructure_types",
            "criticality_data_available",
        ],
    )
    append_features(
        debris_buffers,
        "debris_buffer",
        ["source_id", "scatter_radius_m"],
    )
    append_features(
        grid_gdf,
        "analytics_grid",
        [
            "grid_cell_id",
            "intact_building_count",
            "destroyed_building_count",
            "intact_to_destroyed_ratio",
            "destroyed_building_ratio",
            "heavy_excavation_recommended",
        ],
    )

    return {"type": "FeatureCollection", "features": features}


@router.get("/demo/openfreemap", response_class=HTMLResponse)
def get_openfree_map_demo():
    """Serves a standalone OpenFreeMap visualizer demo file"""
    html_path = os.path.abspath(os.path.join(os.path.dirname(__file__), "../../demo.html"))
    if not os.path.exists(html_path):
        raise HTTPException(status_code=404, detail="demo.html template not found in backend/")
    return FileResponse(html_path)    