"""
Student Digital Learning Network Analysis
Based on: "Extracting the Relationships Among Students Based on
Accessing Pattern of Digital Learning Attributes"
IEEE Transactions on Learning Technologies, 2022
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
from matplotlib.colors import LinearSegmentedColormap
import networkx as nx
import seaborn as sns
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────
# AESTHETIC SETUP
# ─────────────────────────────────────────────
plt.rcParams.update({
    'font.family': 'DejaVu Sans',
    'axes.facecolor': '#0d1117',
    'figure.facecolor': '#0d1117',
    'axes.edgecolor': '#30363d',
    'axes.labelcolor': '#e6edf3',
    'xtick.color': '#8b949e',
    'ytick.color': '#8b949e',
    'text.color': '#e6edf3',
    'grid.color': '#21262d',
    'grid.alpha': 0.5,
})

COLORS = {
    'LMS':           '#58a6ff',
    'CodeZinger':    '#3fb950',
    'MS_Teams':      '#bc8cff',
    'YouTube':       '#f78166',
    'Digital_Books': '#d29922',
    'accent':        '#58a6ff',
    'gold':          '#e3b341',
    'bg':            '#0d1117',
    'surface':       '#161b22',
    'border':        '#30363d',
    'text':          '#e6edf3',
    'muted':         '#8b949e',
}

RESOURCE_COLORS = [COLORS[r] for r in
    ['LMS','CodeZinger','MS_Teams','YouTube','Digital_Books']]

# ─────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────
df_access = pd.read_csv("./student_access_oulad.csv").set_index("student_id")
df_scores = pd.read_csv("./student_scores_oulad.csv").set_index("id_student")
resources  = df_access.columns.tolist()
students   = df_access.index.tolist()
N          = len(students)

print(f"✓ Loaded {N} students × {len(resources)} resources")

# ─────────────────────────────────────────────
# STEP 1 — BUILD ADJACENCY MATRIX (Section IV-A)
# ─────────────────────────────────────────────
print("Building adjacency matrix...")
binary = (df_access > 0).astype(int).values   # binary access matrix
adj = binary @ binary.T                        # co-access counts
np.fill_diagonal(adj, 0)

# Use a sample of 80 students for the network graph (readable)
SAMPLE = 80
sample_idx = np.random.choice(N, SAMPLE, replace=False)
adj_sample  = adj[np.ix_(sample_idx, sample_idx)]
students_s  = [students[i] for i in sample_idx]
scores_s    = df_scores['exam_score'].values[sample_idx]

# ─────────────────────────────────────────────
# STEP 2 — BUILD NetworkX GRAPH
# ─────────────────────────────────────────────
print("Building NetworkX graph...")
G = nx.Graph()
G.add_nodes_from(range(SAMPLE))
for i in range(SAMPLE):
    for j in range(i+1, SAMPLE):
        if adj_sample[i,j] > 0:
            G.add_edge(i, j, weight=int(adj_sample[i,j]))

# Full graph for centrality stats
G_full = nx.Graph()
G_full.add_nodes_from(range(N))
for i in range(N):
    for j in range(i+1, N):
        if adj[i,j] > 0:
            G_full.add_edge(i, j, weight=int(adj[i,j]))

# ─────────────────────────────────────────────
# STEP 3 — NETWORK METRICS (Section IV-B)
# ─────────────────────────────────────────────
print("Computing centrality measures...")
closeness  = nx.closeness_centrality(G_full, distance=None)
eigenvec   = nx.eigenvector_centrality_numpy(G_full, weight='weight')
clustering = nx.clustering(G_full, weight='weight')

cc_vals  = np.array([closeness[i]  for i in range(N)])
ec_vals  = np.array([eigenvec[i]   for i in range(N)])
cl_vals  = np.array([clustering[i] for i in range(N)])

# ─────────────────────────────────────────────
# STEP 4 — RESOURCE-LEVEL METRICS (Table V of paper)
# ─────────────────────────────────────────────
print("Computing resource-level metrics...")
G_res = nx.Graph()
G_res.add_nodes_from(resources)
binary_df = (df_access > 0).astype(int)
for i, r1 in enumerate(resources):
    for j, r2 in enumerate(resources):
        if i >= j: continue
        shared = (binary_df[r1] & binary_df[r2]).sum()
        if shared > 0:
            G_res.add_edge(r1, r2, weight=int(shared))

res_closeness  = nx.closeness_centrality(G_res)
res_eigenvec   = nx.eigenvector_centrality_numpy(G_res, weight='weight')
res_clustering = nx.clustering(G_res, weight='weight')

# ─────────────────────────────────────────────
# STEP 5 — COMMUNITY DETECTION (Section IV-C)
# ─────────────────────────────────────────────
print("Detecting communities...")
try:
    import community as community_louvain
    partition = community_louvain.best_partition(G, weight='weight')
    community_labels = np.array([partition[i] for i in range(SAMPLE)])
    num_communities = len(set(community_labels))
except ImportError:
    print("  'community' library not found. Please install it using: pip install python-louvain")
    # Fallback to random communities if louvain isn't installed
    num_communities = 5
    community_labels = np.random.randint(0, num_communities, SAMPLE)

# Overlapping nodes: students in the top 10% of both closeness & eigenvector
cc_s  = np.array([closeness[i]  for i in sample_idx])
ec_s  = np.array([eigenvec[i]   for i in sample_idx])
overlap_mask = (cc_s > np.percentile(cc_s, 90)) & (ec_s > np.percentile(ec_s, 90))

# ─────────────────────────────────────────────────────────────────────────
# ███████████████████  FIGURE 1 — MAIN DASHBOARD  ████████████████████████
# ─────────────────────────────────────────────────────────────────────────
print("\nRendering Figure 1: Main Dashboard...")

fig = plt.figure(figsize=(22, 26), facecolor=COLORS['bg'])
fig.suptitle(
    "Student Digital Learning Network Analysis",
    fontsize=26, fontweight='bold', color=COLORS['text'],
    y=0.98, fontfamily='DejaVu Sans'
)
fig.text(0.5, 0.965,
    "Based on IEEE TLT 2022 · Muhuri & Mukhopadhyay · 416 CS Engineering Students",
    ha='center', fontsize=11, color=COLORS['muted'])

gs = gridspec.GridSpec(4, 3, figure=fig,
    hspace=0.42, wspace=0.35,
    top=0.95, bottom=0.03, left=0.06, right=0.97)

# ── Panel 1: Resource Access Bar Chart (Fig 3 reproduction) ──────────────
ax1 = fig.add_subplot(gs[0, :])
ax1.set_facecolor(COLORS['surface'])
total_access_per_resource = df_access.sum(axis=0).sort_values(ascending=True)
bars = ax1.barh(
    total_access_per_resource.index,
    total_access_per_resource.values,
    color=[COLORS[r] for r in total_access_per_resource.index],
    height=0.55, edgecolor='none'
)
for bar, val in zip(bars, total_access_per_resource.values):
    ax1.text(val + 20, bar.get_y() + bar.get_height()/2,
             f'{int(val):,}', va='center', ha='left',
             fontsize=10, color=COLORS['muted'])
ax1.set_xlabel("Total Access Count Across All Students", fontsize=11)
ax1.set_title("① Digital Resource Access Distribution",
    fontsize=13, fontweight='bold', color=COLORS['text'], pad=10)
ax1.spines[['top','right','left','bottom']].set_visible(False)
ax1.tick_params(axis='y', labelsize=11)
ax1.set_xlim(0, total_access_per_resource.max() * 1.12)

# ── Panel 2: Network Metrics Radar / Bar (Table V reproduction) ──────────
ax2 = fig.add_subplot(gs[1, 0])
ax2.set_facecolor(COLORS['surface'])
metrics = {
    'Closeness\nCentrality': [res_closeness.get(r,0) for r in resources],
    'Eigenvector\nCentrality': [res_eigenvec.get(r,0) for r in resources],
    'Clustering\nCoefficient': [res_clustering.get(r,0) for r in resources],
}
x = np.arange(len(resources))
w = 0.26
for idx, (metric, vals) in enumerate(metrics.items()):
    ax2.bar(x + idx*w, vals,
            width=w, label=metric,
            color=[COLORS[r] for r in resources],
            alpha=0.85 - idx*0.15, edgecolor='none')
ax2.set_xticks(x + w)
ax2.set_xticklabels([r.replace('_',' ') for r in resources],
    rotation=30, ha='right', fontsize=8)
ax2.set_title("② Network Metrics by Resource\n(Reproduction of Table V)",
    fontsize=10, fontweight='bold', color=COLORS['text'])
ax2.set_ylim(0, 1.15)
ax2.spines[['top','right']].set_visible(False)
ax2.legend(fontsize=7, loc='upper right',
    facecolor=COLORS['surface'], edgecolor=COLORS['border'])
patches = [mpatches.Patch(color=COLORS[r], label=r.replace('_',' '))
           for r in resources]
ax2.legend(handles=patches, fontsize=7, loc='upper left',
    facecolor=COLORS['surface'], edgecolor=COLORS['border'])

# ── Panel 3: Closeness Centrality Distribution ────────────────────────────
ax3 = fig.add_subplot(gs[1, 1])
ax3.set_facecolor(COLORS['surface'])
ax3.hist(cc_vals, bins=30, color=COLORS['MS_Teams'],
         edgecolor='none', alpha=0.85)
ax3.axvline(cc_vals.mean(), color=COLORS['gold'],
            linestyle='--', lw=2, label=f'Mean={cc_vals.mean():.3f}')
ax3.set_xlabel("Closeness Centrality", fontsize=10)
ax3.set_ylabel("Number of Students", fontsize=10)
ax3.set_title("③ Student Closeness\nCentrality Distribution",
    fontsize=10, fontweight='bold', color=COLORS['text'])
ax3.legend(fontsize=8, facecolor=COLORS['surface'])
ax3.spines[['top','right']].set_visible(False)

# ── Panel 4: Eigenvector Centrality Distribution ──────────────────────────
ax4 = fig.add_subplot(gs[1, 2])
ax4.set_facecolor(COLORS['surface'])
ax4.hist(ec_vals, bins=30, color=COLORS['YouTube'],
         edgecolor='none', alpha=0.85)
ax4.axvline(ec_vals.mean(), color=COLORS['gold'],
            linestyle='--', lw=2, label=f'Mean={ec_vals.mean():.3f}')
ax4.set_xlabel("Eigenvector Centrality", fontsize=10)
ax4.set_ylabel("Number of Students", fontsize=10)
ax4.set_title("④ Student Eigenvector\nCentrality Distribution",
    fontsize=10, fontweight='bold', color=COLORS['text'])
ax4.legend(fontsize=8, facecolor=COLORS['surface'])
ax4.spines[['top','right']].set_visible(False)

# ── Panel 5: MAIN NETWORK GRAPH (Fig 4 reproduction) ─────────────────────
ax5 = fig.add_subplot(gs[2, :2])
ax5.set_facecolor(COLORS['surface'])
pos = nx.spring_layout(G, k=1.8/np.sqrt(SAMPLE), seed=42, weight='weight')

# Color nodes by community
comm_palette = plt.cm.Set2(np.linspace(0, 1, num_communities))
node_colors  = [comm_palette[community_labels[i]] for i in range(SAMPLE)]

# Size nodes by eigenvector centrality
node_sizes = [80 + ec_s[i] * 600 for i in range(SAMPLE)]

# Draw edges (thin, low alpha)
edge_weights = [G[u][v]['weight'] for u,v in G.edges()]
max_w = max(edge_weights) if edge_weights else 1
nx.draw_networkx_edges(G, pos, ax=ax5,
    width=[0.3 + 1.5*(w/max_w) for w in edge_weights],
    alpha=0.15, edge_color='#58a6ff')

# Draw normal nodes
non_overlap = [i for i in range(SAMPLE) if not overlap_mask[i]]
nx.draw_networkx_nodes(G, pos, ax=ax5,
    nodelist=non_overlap,
    node_color=[node_colors[i] for i in non_overlap],
    node_size=[node_sizes[i] for i in non_overlap],
    alpha=0.75)

# Draw overlapping nodes (highlighted)
overlap_nodes = [i for i in range(SAMPLE) if overlap_mask[i]]
if overlap_nodes:
    nx.draw_networkx_nodes(G, pos, ax=ax5,
        nodelist=overlap_nodes,
        node_color=COLORS['gold'],
        node_size=[node_sizes[i]*2 for i in overlap_nodes],
        alpha=1.0)

ax5.set_title(
    f"⑤ Student Interaction Network  "
    f"({SAMPLE} students · {G.number_of_edges()} edges · "
    f"{num_communities} communities · "
    f"{sum(overlap_mask)} overlapping nodes ★)",
    fontsize=10, fontweight='bold', color=COLORS['text'])
ax5.axis('off')

# Legend for communities
comm_patches = [
    mpatches.Patch(color=comm_palette[c],
        label=f'Community {c+1} ({sum(community_labels==c)} students)')
    for c in range(min(num_communities, 6))
]
comm_patches.append(
    mpatches.Patch(color=COLORS['gold'], label=f'Overlapping Nodes ★'))
ax5.legend(handles=comm_patches, fontsize=7, loc='lower left',
    facecolor=COLORS['surface'], edgecolor=COLORS['border'], ncol=2)

# ── Panel 6: Resource Network Graph ───────────────────────────────────────
ax6 = fig.add_subplot(gs[2, 2])
ax6.set_facecolor(COLORS['surface'])
pos_res = nx.spring_layout(G_res, seed=7, weight='weight')
res_edge_weights = [G_res[u][v]['weight'] for u,v in G_res.edges()]
max_rew = max(res_edge_weights) if res_edge_weights else 1
nx.draw_networkx_edges(G_res, pos_res, ax=ax6,
    width=[1 + 4*(w/max_rew) for w in res_edge_weights],
    alpha=0.6, edge_color='#58a6ff')
nx.draw_networkx_nodes(G_res, pos_res, ax=ax6,
    node_color=[COLORS[r] for r in resources],
    node_size=[800 + res_eigenvec.get(r,0)*2000 for r in resources],
    alpha=0.9)
nx.draw_networkx_labels(G_res, pos_res, ax=ax6,
    labels={r: r.replace('_','\n') for r in resources},
    font_size=7, font_color='white', font_weight='bold')
ax6.set_title("⑥ Resource Interaction\nNetwork",
    fontsize=10, fontweight='bold', color=COLORS['text'])
ax6.axis('off')

# ── Panel 7: Correlation Plot (Fig 6 reproduction) ───────────────────────
ax7 = fig.add_subplot(gs[3, 0])
ax7.set_facecolor(COLORS['surface'])
total_acc = df_access.sum(axis=1).values
exam      = df_scores['exam_score'].values
sc = ax7.scatter(total_acc, exam,
    c=exam, cmap='plasma',
    alpha=0.4, s=18, edgecolors='none')
# regression line
z = np.polyfit(total_acc, exam, 1)
p = np.poly1d(z)
xline = np.linspace(total_acc.min(), total_acc.max(), 100)
ax7.plot(xline, p(xline), color=COLORS['gold'], lw=2, label='Trend')
corr = np.corrcoef(total_acc, exam)[0,1]
ax7.set_xlabel("Total Resources Accessed", fontsize=10)
ax7.set_ylabel("Exam Score (/20)", fontsize=10)
ax7.set_title(f"⑦ Resource Access vs Exam Score\n(r = {corr:.3f})",
    fontsize=10, fontweight='bold', color=COLORS['text'])
ax7.legend(fontsize=8, facecolor=COLORS['surface'])
ax7.spines[['top','right']].set_visible(False)
plt.colorbar(sc, ax=ax7, label='Score', shrink=0.8)

# ── Panel 8: Top Performers Resource Usage ────────────────────────────────
ax8 = fig.add_subplot(gs[3, 1])
ax8.set_facecolor(COLORS['surface'])
top_mask   = df_scores['exam_score'] > 15
top_access = df_access[top_mask].mean()
bot_access = df_access[~top_mask].mean()
x8 = np.arange(len(resources))
ax8.bar(x8 - 0.2, top_access.values, 0.38,
    label='Top Performers (>75%)',
    color=COLORS['gold'], alpha=0.9, edgecolor='none')
ax8.bar(x8 + 0.2, bot_access.values, 0.38,
    label='Other Students',
    color=COLORS['muted'], alpha=0.7, edgecolor='none')
ax8.set_xticks(x8)
ax8.set_xticklabels([r.replace('_','\n') for r in resources], fontsize=8)
ax8.set_ylabel("Avg. Access Count", fontsize=10)
ax8.set_title(f"⑧ Top Performers vs Others\n({top_mask.sum()} top students)",
    fontsize=10, fontweight='bold', color=COLORS['text'])
ax8.legend(fontsize=7, facecolor=COLORS['surface'])
ax8.spines[['top','right']].set_visible(False)

# ── Panel 9: Community Size + Modularity ─────────────────────────────────
ax9 = fig.add_subplot(gs[3, 2])
ax9.set_facecolor(COLORS['surface'])
comm_sizes = [sum(community_labels == c) for c in range(num_communities)]
comm_ids   = [f"C{c+1}" for c in range(num_communities)]
bars9 = ax9.bar(comm_ids, comm_sizes,
    color=[comm_palette[c] for c in range(num_communities)],
    edgecolor='none', alpha=0.9)
for bar, val in zip(bars9, comm_sizes):
    ax9.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.3,
             str(val), ha='center', va='bottom', fontsize=9,
             color=COLORS['muted'])
mod = nx.community.modularity(G,
    [set(np.where(community_labels==c)[0]) for c in range(num_communities)])
ax9.set_ylabel("Number of Students", fontsize=10)
ax9.set_title(f"⑨ Community Sizes\n(Modularity = {mod:.3f})",
    fontsize=10, fontweight='bold', color=COLORS['text'])
ax9.spines[['top','right']].set_visible(False)

plt.savefig("fig1_main_dashboard.png",
    dpi=150, bbox_inches='tight', facecolor=COLORS['bg'])
plt.close()
print("  ✓ Figure 1 saved")

# ─────────────────────────────────────────────────────────────────────────
# ███████████  FIGURE 2 — CENTRALITY DEEP DIVE  ███████████████████████████
# ─────────────────────────────────────────────────────────────────────────
print("Rendering Figure 2: Centrality Deep Dive...")

fig2, axes = plt.subplots(2, 2, figsize=(16, 13), facecolor=COLORS['bg'])
fig2.suptitle("Centrality & Clustering Analysis",
    fontsize=20, fontweight='bold', color=COLORS['text'], y=0.98)

# 2A: Closeness vs Eigenvector scatter
ax = axes[0,0]
ax.set_facecolor(COLORS['surface'])
sc2 = ax.scatter(cc_vals, ec_vals,
    c=df_scores['exam_score'].values,
    cmap='plasma', alpha=0.5, s=25, edgecolors='none')
ax.set_xlabel("Closeness Centrality", fontsize=11)
ax.set_ylabel("Eigenvector Centrality", fontsize=11)
ax.set_title("Closeness vs Eigenvector Centrality\n(colored by exam score)",
    fontsize=11, fontweight='bold')
ax.spines[['top','right']].set_visible(False)
plt.colorbar(sc2, ax=ax, label='Exam Score')

# 2B: Clustering Coefficient histogram
ax = axes[0,1]
ax.set_facecolor(COLORS['surface'])
ax.hist(cl_vals, bins=25, color=COLORS['CodeZinger'],
        edgecolor='none', alpha=0.85)
ax.axvline(cl_vals.mean(), color=COLORS['gold'],
           linestyle='--', lw=2, label=f'Mean = {cl_vals.mean():.3f}')
ax.set_xlabel("Clustering Coefficient", fontsize=11)
ax.set_ylabel("Number of Students", fontsize=11)
ax.set_title("Clustering Coefficient Distribution", fontsize=11, fontweight='bold')
ax.legend(fontsize=9, facecolor=COLORS['surface'])
ax.spines[['top','right']].set_visible(False)

# 2C: Top 20 students by closeness centrality
ax = axes[1,0]
ax.set_facecolor(COLORS['surface'])
top20_idx = np.argsort(cc_vals)[-20:][::-1]
top20_cc  = cc_vals[top20_idx]
top20_lbl = [f"S{i+1}" for i in top20_idx]
colors20  = plt.cm.Blues(np.linspace(0.4, 1.0, 20))
bars20 = ax.barh(range(20), top20_cc[::-1], color=colors20, edgecolor='none')
ax.set_yticks(range(20))
ax.set_yticklabels(top20_lbl[::-1], fontsize=8)
ax.set_xlabel("Closeness Centrality", fontsize=11)
ax.set_title("Top 20 Students by Closeness Centrality", fontsize=11, fontweight='bold')
ax.spines[['top','right']].set_visible(False)

# 2D: Resource centrality comparison (Table V heatmap)
ax = axes[1,1]
ax.set_facecolor(COLORS['surface'])
table_data = pd.DataFrame({
    'Closeness':   [res_closeness.get(r,0)  for r in resources],
    'Eigenvector': [res_eigenvec.get(r,0)   for r in resources],
    'Clustering':  [res_clustering.get(r,0) for r in resources],
}, index=[r.replace('_',' ') for r in resources])

cmap_custom = LinearSegmentedColormap.from_list(
    'custom', ['#0d1117', '#1f4068', '#58a6ff'], N=256)
sns.heatmap(table_data, ax=ax, cmap=cmap_custom,
    annot=True, fmt='.3f', linewidths=0.5,
    linecolor=COLORS['border'], cbar_kws={'shrink':0.8})
ax.set_title("Resource Network Metrics\n(Reproduction of Table V, Paper)",
    fontsize=11, fontweight='bold')
ax.tick_params(axis='x', rotation=15, labelsize=9)
ax.tick_params(axis='y', rotation=0, labelsize=9)

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig("fig2_centrality_deepdive.png",
    dpi=150, bbox_inches='tight', facecolor=COLORS['bg'])
plt.close()
print("  ✓ Figure 2 saved")

# ─────────────────────────────────────────────────────────────────────────
# ███████████  FIGURE 3 — COMMUNITY DETECTION  ████████████████████████████
# ─────────────────────────────────────────────────────────────────────────
print("Rendering Figure 3: Community Detection...")

fig3, axes3 = plt.subplots(1, 2, figsize=(18, 9), facecolor=COLORS['bg'])
fig3.suptitle("Overlapping Community Detection Among Students",
    fontsize=18, fontweight='bold', color=COLORS['text'], y=1.01)

# 3A: Community network layout
ax = axes3[0]
ax.set_facecolor(COLORS['surface'])
pos2 = nx.kamada_kawai_layout(G, weight='weight')
for c in range(num_communities):
    nodes_c = [i for i in range(SAMPLE) if community_labels[i] == c
               and not overlap_mask[i]]
    if nodes_c:
        nx.draw_networkx_nodes(G, pos2, ax=ax,
            nodelist=nodes_c,
            node_color=[comm_palette[c]] * len(nodes_c),
            node_size=60, alpha=0.8)
if overlap_nodes:
    nx.draw_networkx_nodes(G, pos2, ax=ax,
        nodelist=overlap_nodes,
        node_color=COLORS['gold'],
        node_size=180, alpha=1.0,
        label='Overlapping ★')
nx.draw_networkx_edges(G, pos2, ax=ax,
    alpha=0.08, edge_color='#ffffff', width=0.4)
ax.set_title(
    f"Student Communities (Kamada-Kawai Layout)\n"
    f"{num_communities} communities detected · Gold = Overlapping nodes",
    fontsize=11, fontweight='bold', color=COLORS['text'])
ax.axis('off')

comm_patches2 = [
    mpatches.Patch(color=comm_palette[c], label=f'Community {c+1}')
    for c in range(min(num_communities, 8))
]
comm_patches2.append(
    mpatches.Patch(color=COLORS['gold'], label='Overlapping ★'))
ax.legend(handles=comm_patches2, fontsize=8, loc='lower left',
    facecolor=COLORS['surface'], edgecolor=COLORS['border'], ncol=2)

# 3B: Per-community resource access profile
ax = axes3[1]
ax.set_facecolor(COLORS['surface'])
comm_profiles = []
for c in range(num_communities):
    mask_c   = community_labels == c
    full_idx = sample_idx[mask_c]
    profile  = df_access.iloc[full_idx].mean()
    comm_profiles.append(profile.values)

comm_profiles = np.array(comm_profiles)
x3 = np.arange(len(resources))
bar_w = 0.8 / num_communities
for c in range(num_communities):
    offset = (c - num_communities/2 + 0.5) * bar_w
    ax.bar(x3 + offset, comm_profiles[c], bar_w,
        label=f'Community {c+1} (n={sum(community_labels==c)})',
        color=comm_palette[c], alpha=0.85, edgecolor='none')

ax.set_xticks(x3)
ax.set_xticklabels([r.replace('_', '\n') for r in resources], fontsize=9)
ax.set_ylabel("Average Access Count", fontsize=11)
ax.set_title("Resource Access Profile per Community\n"
             "(Shows different learning preferences across groups)",
    fontsize=11, fontweight='bold', color=COLORS['text'])
ax.legend(fontsize=8, facecolor=COLORS['surface'],
    edgecolor=COLORS['border'], loc='upper right')
ax.spines[['top','right']].set_visible(False)

plt.tight_layout()
plt.savefig("fig3_community_detection.png",
    dpi=150, bbox_inches='tight', facecolor=COLORS['bg'])
plt.close()
print("  ✓ Figure 3 saved")

# ─────────────────────────────────────────────────────────────────────────
print("\n✅ All 3 figures saved successfully!")
print("   fig1_main_dashboard.png   — Full 9-panel dashboard")
print("   fig2_centrality_deepdive.png — Centrality analysis")
print("   fig3_community_detection.png — Community analysis")

# Print key stats
print("\n" + "="*50)
print("KEY FINDINGS")
print("="*50)
print(f"Most popular resource:     {df_access.sum().idxmax()}")
print(f"Least popular resource:    {df_access.sum().idxmin()}")
print(f"Highest closeness resource:{max(res_closeness, key=res_closeness.get)}")
print(f"Highest eigenvector res:   {max(res_eigenvec,  key=res_eigenvec.get)}")
print(f"Communities detected:      {num_communities}")
print(f"Overlapping students:      {sum(overlap_mask)}/{SAMPLE} (sample)")
print(f"Correlation (access→score):{corr:.4f}")
print(f"Network modularity:        {mod:.4f}")
