"""
Visualization Script for Multi-Seed IID QEFA Results

Generates publication-quality plots for IID experiments.
"""

import json
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Set style for publication-quality plots
plt.style.use('seaborn-v0_8-paper')
sns.set_palette("husl")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['xtick.labelsize'] = 9
plt.rcParams['ytick.labelsize'] = 9
plt.rcParams['legend.fontsize'] = 9
plt.rcParams['figure.titlesize'] = 13

# Load results
with open('logs/multi_seed_results_iid/detailed_results.json', 'r') as f:
    results = json.load(f)

output_dir = Path("logs/multi_seed_results_iid/plots")
output_dir.mkdir(parents=True, exist_ok=True)

print("Generating IID plots...")

# 1. Seed-wise Accuracy Comparison
print("  [1/6] Accuracy comparison across seeds...")
fig, ax = plt.subplots(figsize=(10, 5))

seeds = [r['seed'] for r in results]
fedavg_accs = [r['fedavg_accuracy'] for r in results]
qefa_accs = [r['qefa_accuracy'] for r in results]

x = np.arange(len(seeds))
width = 0.35

bars1 = ax.bar(x - width/2, fedavg_accs, width, label='FedAvg', 
               color='#3498db', alpha=0.8, edgecolor='black', linewidth=0.5)
bars2 = ax.bar(x + width/2, qefa_accs, width, label='QEFA',
               color='#e74c3c', alpha=0.8, edgecolor='black', linewidth=0.5)

ax.set_xlabel('Random Seed', fontweight='bold')
ax.set_ylabel('Test Accuracy (%)', fontweight='bold')
ax.set_title('IID Data: FedAvg vs QEFA Accuracy Across 10 Random Seeds', fontweight='bold', pad=20)
ax.set_xticks(x)
ax.set_xticklabels(seeds)
ax.legend(loc='lower right', frameon=True, shadow=True)
ax.grid(axis='y', alpha=0.3, linestyle='--')
ax.set_ylim([85, 100])

# Add value labels on bars
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height,
                f'{height:.1f}%', ha='center', va='bottom', fontsize=7)

plt.tight_layout()
plt.savefig(output_dir / '1_iid_accuracy_comparison.png', bbox_inches='tight')
print(f"    Saved: 1_iid_accuracy_comparison.png")

# 2. Improvement Distribution
print("  [2/6] QEFA improvement distribution...")
fig, ax = plt.subplots(figsize=(10, 5))

improvements = [r['improvement'] for r in results]
colors = ['#2ecc71' if imp > 0 else '#e74c3c' for imp in improvements]

bars = ax.bar(seeds, improvements, color=colors, alpha=0.7, 
              edgecolor='black', linewidth=0.8)

ax.axhline(y=0, color='black', linestyle='-', linewidth=1)
ax.axhline(y=np.mean(improvements), color='#8e44ad', linestyle='--', 
           linewidth=2, label=f'Mean: {np.mean(improvements):.2f}pp')

ax.set_xlabel('Random Seed', fontweight='bold')
ax.set_ylabel('Accuracy Improvement (pp)', fontweight='bold')
ax.set_title('IID Data: QEFA Improvement Over FedAvg Across Seeds', fontweight='bold', pad=20)
ax.grid(axis='y', alpha=0.3, linestyle='--')
ax.legend(frameon=True, shadow=True)

# Add value labels
for i, (bar, imp) in enumerate(zip(bars, improvements)):
    ax.text(bar.get_x() + bar.get_width()/2., imp,
            f'{imp:+.2f}', ha='center', va='bottom' if imp > 0 else 'top', 
            fontsize=8, fontweight='bold')

plt.tight_layout()
plt.savefig(output_dir / '2_iid_improvement_distribution.png', bbox_inches='tight')
print(f"    Saved: 2_iid_improvement_distribution.png")

# 3. Box Plot Comparison
print("  [3/6] Statistical distribution box plots...")
fig, ax = plt.subplots(figsize=(8, 6))

data = pd.DataFrame({
    'FedAvg': fedavg_accs,
    'QEFA': qefa_accs
})

bp = ax.boxplot([fedavg_accs, qefa_accs], tick_labels=['FedAvg', 'QEFA'],
                patch_artist=True, widths=0.6,
                boxprops=dict(facecolor='lightblue', alpha=0.7),
                medianprops=dict(color='red', linewidth=2),
                whiskerprops=dict(linewidth=1.5),
                capprops=dict(linewidth=1.5))

# Color boxes
bp['boxes'][0].set_facecolor('#3498db')
bp['boxes'][1].set_facecolor('#e74c3c')

# Add scatter points
for i, accs in enumerate([fedavg_accs, qefa_accs], 1):
    y = accs
    x = np.random.normal(i, 0.04, size=len(y))
    ax.scatter(x, y, alpha=0.4, s=30, color='black')

ax.set_ylabel('Test Accuracy (%)', fontweight='bold')
ax.set_title('IID Data: Statistical Distribution - FedAvg vs QEFA', fontweight='bold', pad=20)
ax.grid(axis='y', alpha=0.3, linestyle='--')

# Add mean values as annotations
for i, accs in enumerate([fedavg_accs, qefa_accs], 1):
    mean_val = np.mean(accs)
    std_val = np.std(accs)
    ax.text(i, np.max(accs) + 0.5, f'μ={mean_val:.2f}%\nσ={std_val:.2f}%',
            ha='center', fontsize=9, bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

plt.tight_layout()
plt.savefig(output_dir / '3_iid_statistical_distribution.png', bbox_inches='tight')
print(f"    Saved: 3_iid_statistical_distribution.png")

# 4. Convergence Curves for Selected Seeds
print("  [4/6] Convergence curves...")
fig, ax = plt.subplots(figsize=(10, 6))

# Show 3 representative seeds (best, median, worst improvement)
sorted_results = sorted(results, key=lambda x: x['improvement'])
selected_seeds = [
    sorted_results[0],   # Worst improvement
    sorted_results[len(sorted_results)//2],  # Median
    sorted_results[-1]   # Best improvement
]

colors = ['#e74c3c', '#f39c12', '#2ecc71']
labels = ['Worst (+{:.2f}pp)', 'Median (+{:.2f}pp)', 'Best (+{:.2f}pp)']

for i, (result, color, label_template) in enumerate(zip(selected_seeds, colors, labels)):
    rounds = list(range(1, 21))
    label = label_template.format(result['improvement'])
    
    # FedAvg line (dashed)
    ax.plot(rounds, result['fedavg_round_accuracies'], 
            linestyle='--', color=color, alpha=0.5, linewidth=1.5,
            label=f"Seed {result['seed']} FedAvg")
    
    # QEFA line (solid)
    ax.plot(rounds, result['qefa_round_accuracies'], 
            linestyle='-', color=color, alpha=0.9, linewidth=2,
            label=f"Seed {result['seed']} QEFA {label}")

ax.set_xlabel('Communication Round', fontweight='bold')
ax.set_ylabel('Test Accuracy (%)', fontweight='bold')
ax.set_title('IID Data: Training Convergence - Representative Seeds', fontweight='bold', pad=20)
ax.legend(loc='lower right', frameon=True, shadow=True, ncol=2)
ax.grid(alpha=0.3, linestyle='--')

plt.tight_layout()
plt.savefig(output_dir / '4_iid_convergence_curves.png', bbox_inches='tight')
print(f"    Saved: 4_iid_convergence_curves.png")

# 5. Client Weight Comparison (if applicable)
print("  [5/6] Client weight analysis...")
fig, ax = plt.subplots(figsize=(10, 5))

fedavg_weights = [r['fedavg_client_0_weight'] for r in results]
qefa_weights = [r['qefa_client_0_weight'] for r in results]

x = np.arange(len(seeds))
width = 0.35

bars1 = ax.bar(x - width/2, fedavg_weights, width, label='FedAvg (Fixed)', 
               color='#95a5a6', alpha=0.8, edgecolor='black', linewidth=0.5)
bars2 = ax.bar(x + width/2, qefa_weights, width, label='QEFA (Quality-Aware)',
               color='#27ae60', alpha=0.8, edgecolor='black', linewidth=0.5)

ax.axhline(y=50.0, color='red', linestyle='--', linewidth=1.5, 
           label='Expected Equal Weight (50%)', alpha=0.7)

ax.set_xlabel('Random Seed', fontweight='bold')
ax.set_ylabel('Client 0 Weight (%)', fontweight='bold')
ax.set_title('IID Data: Client Weighting Comparison', 
             fontweight='bold', pad=20)
ax.set_xticks(x)
ax.set_xticklabels(seeds)
ax.legend(loc='upper right', frameon=True, shadow=True)
ax.grid(axis='y', alpha=0.3, linestyle='--')
ax.set_ylim([45, 55])

plt.tight_layout()
plt.savefig(output_dir / '5_iid_client_weight_comparison.png', bbox_inches='tight')
print(f"    Saved: 5_iid_client_weight_comparison.png")

# 6. Correlation Analysis
print("  [6/6] Correlation heatmap...")
fig, ax = plt.subplots(figsize=(8, 7))

# Create correlation matrix
corr_data = pd.DataFrame({
    'FedAvg Acc': fedavg_accs,
    'QEFA Acc': qefa_accs,
    'Improvement': improvements,
    'QEFA Client 0 Weight': qefa_weights
})

corr_matrix = corr_data.corr()

# Create heatmap
sns.heatmap(corr_matrix, annot=True, fmt='.3f', cmap='coolwarm', 
            center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8},
            vmin=-1, vmax=1, ax=ax)

ax.set_title('IID Data: Correlation Analysis - Metrics Relationship', 
             fontweight='bold', pad=20)

plt.tight_layout()
plt.savefig(output_dir / '6_iid_correlation_analysis.png', bbox_inches='tight')
print(f"    Saved: 6_iid_correlation_analysis.png")

print(f"\n✅ All IID plots saved to: {output_dir}/")
print("\nPlots generated:")
print("  1. Accuracy comparison across seeds")
print("  2. QEFA improvement distribution")
print("  3. Statistical distribution box plots")
print("  4. Convergence curves (representative seeds)")
print("  5. Client weight comparison")
print("  6. Correlation analysis heatmap")
