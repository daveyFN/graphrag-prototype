#!/usr/bin/env python3
"""Visualize the LightRAG knowledge graph as an interactive HTML page."""

import networkx as nx
from pyvis.network import Network

# Load the graph
G = nx.read_graphml("lightrag_working/graph_chunk_entity_relation.graphml")

print(f"Graph: {G.number_of_nodes()} nodes, {G.number_of_edges()} edges")

# Create interactive visualization
net = Network(
    height="900px",
    width="100%",
    bgcolor="#1a1a2e",
    font_color="white",
    directed=True,
    select_menu=True,
    filter_menu=True,
)

# Physics for nice layout
net.barnes_hut(gravity=-3000, central_gravity=0.3, spring_length=200)

# Color map for entity types
type_colors = {
    "person": "#e74c3c",
    "organization": "#3498db",
    "product": "#2ecc71",
    "project": "#f39c12",
    "technology": "#9b59b6",
    "location": "#1abc9c",
    "event": "#e67e22",
    "date": "#95a5a6",
    "amount": "#f1c40f",
}

for node_id, data in G.nodes(data=True):
    label = data.get("label", node_id)
    entity_type = data.get("entity_type", "").lower()
    description = data.get("description", "")

    color = type_colors.get(entity_type, "#7f8c8d")
    # Scale node size by degree
    degree = G.degree(node_id)
    size = 15 + degree * 5

    title = f"<b>{label}</b><br>Type: {entity_type}<br>Connections: {degree}"
    if description:
        # Truncate long descriptions for tooltip
        desc = description[:300] + "..." if len(description) > 300 else description
        title += f"<br><br>{desc}"

    net.add_node(node_id, label=label, color=color, size=size, title=title)

for src, dst, data in G.edges(data=True):
    label = data.get("label", "")
    description = data.get("description", "")
    weight = float(data.get("weight", 1))

    title = f"<b>{label}</b>"
    if description:
        desc = description[:300] + "..." if len(description) > 300 else description
        title += f"<br>{desc}"

    net.add_edge(src, dst, title=title, label=label, width=max(1, weight), arrows="to")

output = "graph_visualization.html"
net.save_graph(output)
print(f"Saved to {output} — open in your browser")
