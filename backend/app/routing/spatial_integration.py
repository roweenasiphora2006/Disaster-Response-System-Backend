import geopandas as gpd
import osmnx as ox

HARD_BLOCK_CLASSES = {"damaged", "minor-damage", "major-damage", "destroyed"}


def apply_risk_aware_penalties(router, damage_gdf, buffer_meters=15):
    """Block roads near any predicted damage using a metric safety buffer."""
    graph_edges = ox.graph_to_gdfs(router.graph, nodes=False, fill_edge_geometry=True)
    graph_crs = graph_edges.crs or router.graph.graph.get("crs")
    if graph_crs is None:
        raise ValueError("The road graph must declare its coordinate reference system.")
    if damage_gdf.crs is None:
        raise ValueError("Damage polygons must declare their coordinate reference system.")

    metric_crs = damage_gdf.estimate_utm_crs()
    if metric_crs is None:
        raise ValueError("Unable to determine a metric CRS for road-risk analysis.")

    graph_edges = graph_edges.set_crs(graph_crs, allow_override=True).to_crs(metric_crs)
    damage_metric = damage_gdf.to_crs(metric_crs)

    for _, _, _, data in router.graph.edges(keys=True, data=True):
        base_weight = float(data.get("base_weight", data.get("travel_time", data.get("length", 1.0))))
        data["base_weight"] = base_weight
        data["adjusted_weight"] = base_weight
        data["risk_multiplier"] = 1.0
        data["risk_level"] = "low"
        data["is_blocked"] = False

    affected_edges = set()
    for damage_class in HARD_BLOCK_CLASSES:
        class_damage = damage_metric[damage_metric["damage_class"] == damage_class]
        if class_damage.empty:
            continue

        buffered_damage = class_damage[["geometry"]].copy()
        buffered_damage["geometry"] = buffered_damage.geometry.buffer(buffer_meters)
        intersections = gpd.sjoin(graph_edges, buffered_damage, how="inner", predicate="intersects")
        for edge_index in intersections.index.unique():
            u, v, key = edge_index
            edge_data = router.graph[u][v][key]
            affected_edges.add(edge_index)
            edge_data["is_blocked"] = True
            edge_data["adjusted_weight"] = float("inf")
            edge_data["risk_level"] = "blocked"

    return len(affected_edges)
