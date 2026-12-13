import re
from collections import defaultdict
from itertools import combinations
from urllib.parse import unquote

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import networkx as nx

# Parse report.md: "## Person_N (...)" headings followed by table rows "| [name](uri) | age |"
person_images = defaultdict(set)
person = None
with open("report.md") as f:
    for line in f:
        h = re.match(r"## (Person_\d+)", line)
        if h:
            person = h.group(1)
            continue
        row = re.match(r"\| \[.*\]\((.*)\) \|", line)
        if row and person:
            person_images[person].add(unquote(row.group(1)))  # link path = unique photo id

# Person_0 is a catch-all cluster (many different people merged), not a real person
#EXCLUDE = {"Person_0"}
# for p in EXCLUDE:
#     person_images.pop(p, None)

# Edge weight = number of photos two people appear in together
G = nx.Graph()
for p, imgs in person_images.items():
    G.add_node(p, photos=len(imgs))
shared = {}
for a, b in combinations(person_images, 2):
    common = person_images[a] & person_images[b]
    if common:
        G.add_edge(a, b, weight=len(common))
        shared[(a, b)] = common

for (a, b), imgs in sorted(shared.items(), key=lambda kv: -len(kv[1])):
    print(f"{a} <-> {b}: {len(imgs)} shared photo(s)")
print(f"{G.number_of_nodes()} people, {G.number_of_edges()} connections")

# Isolated people (no shared photos) just add clutter, so leave them out of the drawing
isolates = [n for n in G if G.degree(n) == 0]
G.remove_nodes_from(isolates)
print(f"Drawing {G.number_of_nodes()} connected people ({len(isolates)} with no shared photos omitted)")

import math
comps = sorted(nx.connected_components(G), key=len, reverse=True)
giant, small = comps[0], comps[1:]

# Lay out the giant component on its own, then pack the small groups in a grid beside it
pos = {}
sub = G.subgraph(giant)
gp = nx.spring_layout(sub, k=14 / len(giant) ** 0.5, iterations=800, seed=42, weight=None, scale=22)
pos.update(gp)
cols = max(1, math.ceil(math.sqrt(len(small) / 1.5)))
for i, comp in enumerate(small):
    cp = nx.spring_layout(G.subgraph(comp), k=2.5 / len(comp) ** 0.5, iterations=500, seed=1, weight=None, scale=min(2.4, 0.7 + 0.25 * len(comp))) if len(comp) > 1 else {next(iter(comp)): (0, 0)}
    cx, cy = 32 + (i % cols) * 5.4, 20 - (i // cols) * 5.4
    for n, (x, y) in cp.items():
        pos[n] = (cx + x, cy + y)

# Push apart any nodes closer than a label width so clusters and labels don't overlap
import numpy as np
nodes = list(pos)
P = np.array([pos[n] for n in nodes], dtype=float)
MIN_DIST = 1.5
for _ in range(500):
    diff = P[:, None, :] - P[None, :, :]
    dist = np.linalg.norm(diff, axis=2) + np.eye(len(P))
    push = np.where(dist < MIN_DIST, (MIN_DIST - dist) / dist, 0)
    if not push.any():
        break
    P += 0.5 * (diff * push[:, :, None]).sum(axis=1) * 0.5
pos = {n: tuple(p) for n, p in zip(nodes, P)}

fig, ax = plt.subplots(figsize=(36, 24))
sizes = [40 + 25 * math.sqrt(G.nodes[n]["photos"]) for n in G]
multi = [(u, v) for u, v, d in G.edges(data=True) if d["weight"] > 1]
single = [(u, v) for u, v, d in G.edges(data=True) if d["weight"] == 1]
nx.draw_networkx_edges(G, pos, edgelist=single, width=0.5, alpha=0.25, edge_color="gray", ax=ax)
nx.draw_networkx_edges(G, pos, edgelist=multi, width=[1 + 1.5 * G[u][v]["weight"] for u, v in multi], alpha=0.8, edge_color="#e45756", ax=ax)
degree = dict(G.degree())
nx.draw_networkx_nodes(G, pos, node_size=sizes, node_color=[degree[n] for n in G], cmap="viridis", alpha=0.9, edgecolors="white", linewidths=0.5, ax=ax)
labels = {n: n.replace("Person_", "P") for n in G }#if G.nodes[n]["photos"] >= 2}
label_pos = {n: (x, y + 0.35) for n, (x, y) in pos.items()}
nx.draw_networkx_labels(G, label_pos, labels=labels, font_size=10, font_weight="bold", font_color="black",
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85), ax=ax)
ax.set_title("People connected by shared photos\nnode size = photos appeared in, color = number of connections, "
             "red edges = 2+ shared photos (labeled: people in 2+ photos)", fontsize=14)
ax.axis("off")
fig.tight_layout()
fig.savefig("graph.png", dpi=100)
print("Saved graph.png")
