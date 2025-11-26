import psycopg2
import matplotlib.pyplot as plt
import numpy as np
from collections import defaultdict
import os

# ================================
# Configuration & Setup
# ================================
pre_save_png = "/home/pilotscope/PilotScopeCore/test_example_algorithms/"
os.makedirs(pre_save_png, exist_ok=True)

# ================================
# PostgreSQL connection
# ================================
try:
    conn = psycopg2.connect(
        host="127.0.0.1",
        port=5432,
        user="pilotscope",
        password="pilotscope",
        database="PilotScopeUserData"
    )
except Exception as e:
    print(f"Database connection failed: {e}")
    exit(1)

cursor = conn.cursor(name="large_cursor")
cursor.itersize = 2000

sql = """
SELECT query, card, "estCard"
FROM mscn_imdbload_pretrain_data_table_simple;
"""
cursor.execute(sql)

# ================================
# Helper: extract element count
# ================================
def count_elements(query_text):
    if "/*" not in query_text:
        return 0
    part = query_text.split("/*")[1].split("*/")[0].strip()
    if part.startswith("(") and part.endswith(")"):
        part = part[1:-1]
    return len([p.strip() for p in part.split(",")])

# ================================
# Load and process (streaming)
# ================================
x_vals = []        # Number of elements (Complexity)
y_vals = []        # Ratio (card / estCard)
colors = []        # Color for scatter
q_errors = []      # q-error metric
all_cards = []     # True Cardinality
all_est_cards = [] # Estimated Cardinality

print("Fetching and processing data...")

for row in cursor:
    query_text, card, estCard = row
    
    # Ensure float
    card = float(card)
    estCard = float(estCard)
    
    if estCard == 0 or card == 0:
        continue
        
    n_elements = count_elements(query_text)
    
    # Calculate metrics
    ratio = card / estCard
    # q-error is always >= 1
    q_error = max(ratio, estCard / card) 

    # Append
    x_vals.append(n_elements)
    y_vals.append(ratio)
    q_errors.append(q_error)
    
    all_cards.append(card)
    all_est_cards.append(estCard)

    # Log scale for color mapping
    colors.append(np.log10(ratio + 1e-6))

cursor.close()
conn.close()

# Convert to numpy arrays
x_vals = np.array(x_vals)
y_vals = np.array(y_vals)
colors = np.array(colors)
q_errors = np.array(q_errors)
all_cards = np.array(all_cards)
all_est_cards = np.array(all_est_cards)

print(f"Data loaded. Total points: {len(x_vals)}")

# ================================
# 1. Scatter Plot (Complexity vs Ratio)
# ================================
plt.figure(figsize=(10, 7))
plt.scatter(x_vals, y_vals, s=10, c=colors, cmap="viridis", alpha=0.8)
plt.yscale("log")
plt.xlabel("Query Complexity (Number of Joins/Tables)")
plt.ylabel("Ratio (True / Est) [Log Scale]")
plt.title("Estimation Ratio vs Query Complexity")
plt.colorbar(label="log10(Ratio)")
plt.grid(True, which="both", linestyle='--', linewidth=0.5, alpha=0.7)
plt.savefig(f"{pre_save_png}scatter_log_color.png", dpi=150)
plt.close()

# ================================
# 2. Hexbin Density Plot
# ================================
plt.figure(figsize=(10, 7))
plt.hexbin(x_vals, y_vals, gridsize=30, bins="log", cmap="inferno")
plt.yscale("log")
plt.xlabel("Query Complexity")
plt.ylabel("Ratio (True / Est) [Log Scale]")
plt.title("Density of Estimation Ratios")
plt.colorbar(label="log10(Count)")
plt.savefig(f"{pre_save_png}hexbin_density.png", dpi=150)
plt.close()

# ================================
# 3. Box Plot (Ratio Grouped by Complexity)
# ================================
groups = defaultdict(list)
for x, y in zip(x_vals, y_vals):
    groups[x].append(y)

sorted_keys = sorted(groups.keys())
data = [groups[k] for k in sorted_keys]

plt.figure(figsize=(12, 7))
plt.boxplot(data, labels=sorted_keys, showfliers=False, patch_artist=True,
            boxprops=dict(facecolor='lightblue', color='blue'),
            medianprops=dict(color='red', linewidth=1.5))
plt.yscale("log")
plt.xlabel("Query Complexity (Number of Elements)")
plt.ylabel("Ratio Distribution (Log Scale)")
plt.title("Ratio Variance by Query Complexity")
plt.grid(True, axis='y', linestyle='--', alpha=0.5)
plt.savefig(f"{pre_save_png}boxplot_ratio_by_x.png", dpi=150)
plt.close()

# ================================
# [新增] 3.5. Box Plot (Q-Error Grouped by Complexity)
# ================================
# 这里的目的是观察：随着查询变复杂，误差的绝对幅度（Q-Error）是否变大
q_groups = defaultdict(list)
for x, q in zip(x_vals, q_errors):
    q_groups[x].append(q)

sorted_q_keys = sorted(q_groups.keys())
q_data = [q_groups[k] for k in sorted_q_keys]

plt.figure(figsize=(12, 7))
plt.boxplot(q_data, labels=sorted_q_keys, showfliers=False, patch_artist=True,
            boxprops=dict(facecolor='lightgreen', color='green'), # 使用绿色区分
            medianprops=dict(color='orange', linewidth=1.5))
plt.yscale("log") # Q-Error 跨度通常很大，Log 轴是必须的
plt.xlabel("Query Complexity (Number of Elements)")
plt.ylabel("Q-Error (Log Scale)")
plt.title("Q-Error Distribution by Query Complexity")
plt.grid(True, axis='y', linestyle='--', alpha=0.5)

# 添加一条参考线 y=1 (完美估计)
plt.axhline(y=1, color='black', linestyle=':', label='Perfect Estimation (1.0)')
plt.legend()

plt.savefig(f"{pre_save_png}boxplot_qerror_by_x.png", dpi=150)
plt.close()

# ================================
# 4. Q-Error Distribution (Buckets)
# ================================
bins = [1, 2, 5, 10, 100, float('inf')]
labels = ['1-2', '2-5', '5-10', '10-100', '>100']
counts = [0] * len(labels)

for q in q_errors:
    if q < 1: continue 
    if q < 2: counts[0] += 1
    elif q < 5: counts[1] += 1
    elif q < 10: counts[2] += 1
    elif q < 100: counts[3] += 1
    else: counts[4] += 1

plt.figure(figsize=(10, 7))
bars = plt.bar(labels, counts, color='skyblue', edgecolor='black')
plt.xlabel("Q-Error Range")
plt.ylabel("Frequency (Number of Queries)")
plt.title("Q-Error Distribution Summary")

for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
             f'{height}', ha='center', va='bottom')

plt.grid(True, axis='y', alpha=0.3)
plt.savefig(f"{pre_save_png}q_error_distribution.png", dpi=150)
plt.close()

# ================================
# 5. Estimated vs True Cardinality
# ================================
plt.figure(figsize=(10, 10))
plt.scatter(all_est_cards, all_cards, s=10, c='royalblue', alpha=0.5)

min_val = min(min(all_cards), min(all_est_cards))
max_val = max(max(all_cards), max(all_est_cards))

plt.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Ideal (y=x)')

plt.xscale("log")
plt.yscale("log")
plt.xlabel("Estimated Cardinality (Log Scale)")
plt.ylabel("True Cardinality (Log Scale)")
plt.title("Estimated vs True Cardinality")
plt.legend()
plt.grid(True, which="both", linestyle='--', linewidth=0.5, alpha=0.5)

plt.axis('equal') 
plt.xscale("log")
plt.yscale("log")
plt.xlim(min_val * 0.5, max_val * 2)
plt.ylim(min_val * 0.5, max_val * 2)

plt.savefig(f"{pre_save_png}estCard_vs_card.png", dpi=150)
plt.close()

# ================================
# Summary
# ================================
print("Charts successfully saved to:", pre_save_png)
print("1. scatter_log_color.png")
print("2. hexbin_density.png")
print("3. boxplot_ratio_by_x.png (原 Ratio 箱图)")
print("4. boxplot_qerror_by_x.png (新增 Q-Error 箱图)")
print("5. q_error_distribution.png")
print("6. estCard_vs_card.png")