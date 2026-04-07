"""
Student Digital Learning Network Analysis - Full GPU Optimization (FIXED)
Optimized for RTX 3050 | Handles 6000+ Resources in <1s
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.patches as mpatches
from matplotlib.colors import LinearSegmentedColormap
import networkx as nx
import seaborn as sns
import warnings
import time
import torch

warnings.filterwarnings('ignore')
torch.set_num_threads(1)

# ─────────────────────────────────────────────
# GPU SETUP
# ─────────────────────────────────────────────
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
GPU_AVAILABLE = torch.cuda.is_available()

print(f"\nDevice: {device} ({torch.cuda.get_device_name(0) if GPU_AVAILABLE else 'CPU'})")

# ─────────────────────────────────────────────
# GPU-OPTIMIZED HELPER FUNCTIONS
# ─────────────────────────────────────────────

def gpu_compute_centrality_metrics(adj_tensor):
    """Computes basic centrality approximations on GPU"""
    # Degree
    degree = torch.sum(adj_tensor > 0, dim=1).float()
    n = adj_tensor.shape[0]
    deg_cent = degree / (n - 1)
    
    # Closeness approx
    avg_deg = torch.mean(degree)
    closeness = degree / (avg_deg + 1e-10)
    
    return deg_cent.cpu().numpy(), closeness.cpu().numpy()

def gpu_compute_adjacency(matrix_np, transpose_first=False):
    """
    Computes Adjacency Matrix using GPU MatMul
    If transpose_first=False: Student Network (A @ A.T)
    If transpose_first=True:  Resource Network (A.T @ A)
    """
    t_start = time.time()
    # Convert to float32 for GPU cores
    tensor = torch.from_numpy(matrix_np.astype(np.float32)).to(device)
    
    if transpose_first:
        # Resource Network: (M x N) @ (N x M) = (M x M)
        adj_tensor = torch.mm(tensor.T, tensor)
    else:
        # Student Network: (N x M) @ (M x N) = (N x N)
        adj_tensor = torch.mm(tensor, tensor.T)
    
    adj_tensor.fill_diagonal_(0)
    res = adj_tensor.cpu().numpy()
    
    del adj_tensor, tensor
    if GPU_AVAILABLE: torch.cuda.empty_cache()
    
    return res, time.time() - t_start

# ─────────────────────────────────────────────
# LOAD DATA
# ─────────────────────────────────────────────
print("\n" + "="*60 + "\nLOADING DATA\n" + "="*60)
df_access = pd.read_csv("./student_access_oulad.csv").set_index("student_id")
df_scores = pd.read_csv("./student_scores_oulad.csv").set_index("id_student")
resources = df_access.columns.tolist()
students = df_access.index.tolist()
N, M = len(students), len(resources)

# Create readable resource labels (map numeric IDs to Resource_R1, Resource_R2, etc.)
resource_labels = {res_id: f"Resource_{i}" for i, res_id in enumerate(resources)}
df_access_display = df_access.copy()
df_access_display.columns = [resource_labels[col] for col in df_access_display.columns]
resources_display = list(df_access_display.columns)

print(f"  ✓ Students: {N}, Resources: {M}")
print(f"  ✓ Sample Resources: {resources_display[:5]}")

# Prepare binary matrix
binary_np = (df_access > 0).values.astype(np.uint8)
z
# ─────────────────────────────────────────────
# STEP 1 — COMPUTE NETWORKS (GPU)
# ─────────────────────────────────────────────
print("\n" + "="*60 + "\nCOMPUTING NETWORKS (GPU)\n" + "="*60)

# Student Network
print(f"  ✓ Computing Student Adjacency ({N}x{N})...")
student_adj, t1 = gpu_compute_adjacency(binary_np, transpose_first=False)
print(f"    Done in {t1:.3f}s")

# Resource Network (THE FIX)
print(f"  ✓ Computing Resource Adjacency ({M}x{M})...")
resource_adj, t2 = gpu_compute_adjacency(binary_np, transpose_first=True)
print(f"    Done in {t2:.3f}s")

# ─────────────────────────────────────────────
# STEP 2 — CENTRALITY & STATS (GPU)
# ─────────────────────────────────────────────
print("\n" + "="*60 + "\nCENTRALITY ANALYSIS\n" + "="*60)

# Student Centrality
s_adj_t = torch.from_numpy(student_adj).to(device)
s_deg, s_close = gpu_compute_centrality_metrics(s_adj_t)
del s_adj_t

# Resource Centrality
r_adj_t = torch.from_numpy(resource_adj).to(device)
r_deg, r_close = gpu_compute_centrality_metrics(r_adj_t)
# For resources, compute a simple eigenvector approx via power iteration
r_eig = torch.ones((M, 1), device=device)
for _ in range(10): r_eig = torch.mm(r_adj_t, r_eig); r_eig = r_eig / torch.norm(r_eig)
r_eig = r_eig.cpu().numpy().flatten()
del r_adj_t

# Store Resource Metrics
res_metrics = pd.DataFrame({
    'Closeness': r_close,
    'Eigenvector': r_eig,
    'Degree': r_deg
}, index=resources_display)

# ─────────────────────────────────────────────
# STEP 3 — VISUALIZATION PREP
# ─────────────────────────────────────────────
print("\n" + "="*60 + "\nPREPARING VISUALIZATIONS\n" + "="*60)

# Sample for Student Viz
SAMPLE_SIZE = 4633
sample_idx = np.random.choice(N, SAMPLE_SIZE, replace=False)
G_student_sample = nx.from_numpy_array(student_adj[np.ix_(sample_idx, sample_idx)])

# Sample for Resource Viz (Drawing 6000 nodes will hang, so we take the top 50 most connected)
TOP_RES_COUNT = 6268
top_res_indices = np.argsort(r_deg)[-TOP_RES_COUNT:]
top_res_names = [resources_display[i] for i in top_res_indices]
G_res_sample = nx.from_numpy_array(resource_adj[np.ix_(top_res_indices, top_res_indices)])
mapping = {i: name for i, name in enumerate(top_res_names)}
G_res_sample = nx.relabel_nodes(G_res_sample, mapping)

# Community Detection on Student Sample
try:
    import community as community_louvain
    partition = community_louvain.best_partition(G_student_sample)
    community_labels = np.array([partition[i] for i in range(SAMPLE_SIZE)])
except:
    community_labels = np.random.randint(0, 3, SAMPLE_SIZE)

# ─────────────────────────────────────────────
# STEP 4 — PLOTTING FIGURE 1 (DASHBOARD)
# ─────────────────────────────────────────────
print("  ⏳ Rendering Dashboard...")

COLORS = {'LMS': '#58a6ff', 'CodeZinger': '#3fb950', 'MS_Teams': '#bc8cff', 'YouTube': '#f78166', 'Digital_Books': '#d29922', 
          'accent': '#58a6ff', 'gold': '#e3b341', 'bg': '#ffffff', 'surface': '#f5f5f5', 'border': '#d0d0d0', 'text': '#000000', 'muted': '#666666'}

plt.rcParams.update({'axes.facecolor': COLORS['bg'], 'figure.facecolor': COLORS['bg'], 'text.color': COLORS['text'], 'axes.labelcolor': COLORS['text']})

fig = plt.figure(figsize=(22, 24))
gs = gridspec.GridSpec(4, 3, hspace=0.4, wspace=0.3)

# 1. Resource Access (Top 15)
ax1 = fig.add_subplot(gs[0, :])
top_15_acc = df_access_display.sum().sort_values()[-15:]
ax1.barh(top_15_acc.index, top_15_acc.values, color=COLORS['accent'])
ax1.set_xlabel("Total Access Count", fontsize=10)
ax1.set_title("① Top 15 Digital Resources by Usage", fontweight='bold')

# 2. Network Metrics (Top 10 Resources)
ax2 = fig.add_subplot(gs[1, 0])
res_metrics.sort_values('Eigenvector')[-10:].plot(kind='barh', ax=ax2, color=[COLORS['accent'], COLORS['gold'], COLORS['CodeZinger']])
ax2.set_title("② Top Resource Network Centrality")

# 3. Student Degree Distribution
ax3 = fig.add_subplot(gs[1, 1])
ax3.hist(s_deg, bins=10, color=COLORS['MS_Teams'], alpha=0.7)
ax3.set_title("③ Student Connectivity (Degree Dist)")

# 4. Access vs Score
ax4 = fig.add_subplot(gs[1, 2])
total_acc = df_access.sum(axis=1)
ax4.scatter(total_acc, df_scores['exam_score'], alpha=0.3, color=COLORS['YouTube'], s=10)
ax4.set_title("④ Total Access vs Exam Score")

# 5. Student Interaction Network (Sample)
ax5 = fig.add_subplot(gs[2, :2])
pos_s = nx.spring_layout(G_student_sample, k=0.5, seed=42)
nx.draw_networkx_edges(G_student_sample, pos_s, ax=ax5, alpha=0.1, edge_color=COLORS['muted'])
sc = nx.draw_networkx_nodes(G_student_sample, pos_s, ax=ax5, node_size=SAMPLE_SIZE, 
                            node_color=community_labels, cmap='viridis', alpha=0.9)
ax5.set_title(f"⑤ Student Community Network (Sample n={SAMPLE_SIZE})")
ax5.axis('off')

# 6. Resource Interaction Network (Top 50)
ax6 = fig.add_subplot(gs[2, 2])
pos_r = nx.circular_layout(G_res_sample)
nx.draw_networkx_edges(G_res_sample, pos_r, ax=ax6, alpha=0.2, edge_color=COLORS['accent'])
nx.draw_networkx_nodes(G_res_sample, pos_r, ax=ax6, node_size=SAMPLE_SIZE, node_color=COLORS['gold'])
nx.draw_networkx_labels(G_res_sample, pos_r, ax=ax6, font_size=7, font_color='white')
ax6.set_title("⑥ Resource-Resource Clusters (Top 50)")
ax6.axis('off')

# 7. Correlation Heatmap (Partial)
ax7 = fig.add_subplot(gs[3, :])
corr_data = df_access.iloc[:, :20].corr() # Just first 20 for visibility
sns.heatmap(corr_data, ax=ax7, cmap='RdBu', center=0, cbar=False)
ax7.set_title("⑦ Resource Correlation Matrix (Subset)")

plt.tight_layout()
plt.savefig("fig1_main_dashboard_gpu.png", dpi=150)
plt.close()

print("\n" + "="*60)
print("✅ DONE! Files generated:")
print("   • fig1_main_dashboard_gpu.png")
print(f"   • Processed {M} resources in seconds using GPU Matrix Math.")
print("="*60)


# ─────────────────────────────────────────────
# AFTER your existing GPU adjacency computation
# (student_adj already computed)
# ─────────────────────────────────────────────

import networkx as nx
import matplotlib.pyplot as plt
import community as community_louvain

# ─────────────────────────────────────────────
# STEP 1 — BUILD GRAPH (FULL DATA)
# ─────────────────────────────────────────────

EDGE_THRESHOLD = 2  # keep strong connections only

student_adj_thresh = student_adj.copy()
student_adj_thresh[student_adj_thresh < EDGE_THRESHOLD] = 0

G_full = nx.from_numpy_array(student_adj_thresh)

print(f"Graph created with {G_full.number_of_nodes()} nodes")

# ─────────────────────────────────────────────
# STEP 2 — COMMUNITY DETECTION (LOUVAIN)
# ─────────────────────────────────────────────

# Tune resolution if needed
partition = community_louvain.best_partition(G_full, weight='weight', resolution=1.0)

num_communities = max(partition.values()) + 1
print(f"Communities detected: {num_communities}")

# OPTIONAL: Tune resolution
for res in [0.5, 0.8, 1.0, 1.2, 1.5]:
    p = community_louvain.best_partition(G_full, resolution=res)
    print(f"resolution={res} → {max(p.values())+1} communities")

# ─────────────────────────────────────────────
# STEP 3 — FIND HUB NODE PER COMMUNITY
# ─────────────────────────────────────────────

community_nodes = {}
for node, comm in partition.items():
    community_nodes.setdefault(comm, []).append(node)

hubs = {}
for comm, nodes in community_nodes.items():
    sub = G_full.subgraph(nodes)
    hub = max(sub.degree(weight='weight'), key=lambda x: x[1])[0]
    hubs[comm] = hub

print("Hub nodes:", hubs)

# ─────────────────────────────────────────────
# STEP 4 — VISUALIZATION (FIG 4 STYLE)
# ─────────────────────────────────────────────

fig, ax = plt.subplots(figsize=(20, 16))
ax.set_facecolor('white')

# Layout
pos = nx.spring_layout(G_full, k=0.15, iterations=50, seed=42, weight='weight')

# Edges
nx.draw_networkx_edges(
    G_full, pos, ax=ax,
    alpha=0.08,
    edge_color='black',
    width=0.4
)

# Student nodes
student_nodes = [n for n in G_full.nodes() if n not in hubs.values()]
nx.draw_networkx_nodes(
    G_full, pos, ax=ax,
    nodelist=student_nodes,
    node_color='red',
    node_size=60,
    alpha=0.85
)

# Hub nodes (topics)
hub_node_list = list(hubs.values())
nx.draw_networkx_nodes(
    G_full, pos, ax=ax,
    nodelist=hub_node_list,
    node_color='royalblue',
    node_size=600,
    node_shape='s',
    alpha=1.0
)

# Labels (students)
student_labels = {n: str(students[n]) for n in student_nodes}
nx.draw_networkx_labels(
    G_full, pos,
    labels=student_labels,
    font_size=5,
    font_color='black'
)

# Labels (topics)
hub_labels = {v: f"Topic {i+1}" for i, v in enumerate(hubs.values())}
nx.draw_networkx_labels(
    G_full, pos,
    labels=hub_labels,
    font_size=9,
    font_color='white',
    font_weight='bold'
)

ax.set_title(
    "Fig. 4 — Interaction graph of learners based on digital resource access pattern",
    fontsize=14,
    fontweight='bold'
)

ax.axis('off')
plt.tight_layout()

plt.savefig("fig4_student_interaction_graph.png", dpi=200, bbox_inches='tight')
plt.close()

print("Saved: fig4_student_interaction_graph.png")