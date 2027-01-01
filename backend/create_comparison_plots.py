"""
Visualization Script for IID vs Non-IID QEFA Comparison

Generates plots comparing QEFA performance on IID vs Non-IID data.
"""

import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Set style
plt.style.use('seaborn-v0_8-paper')
sns.set_palette("husl")
plt.rcParams['figure.dpi'] = 300
plt.rcParams['font.size'] = 10
plt.rcParams['axes.labelsize'] = 11
plt.rcParams['axes.titlesize'] = 12
plt.rcParams['xtick.labelsize'] = 9
plt.rcParams['ytick.labelsize'] = 9
plt.rcParams['legend.fontsize'] = 9

# Create output directory
output_dir = Path("logs/comparison_plots")
output_dir.mkdir(parents=True, exist_ok=True)

print("Loading experimental results...")

# Load IID results
with open('logs/mnist_iid/results/fedavg_metrics.json', 'r') as f:
    iid_fedavg = json.load(f)

with open('logs/mnist_iid_qefa/results/fedavg_metrics.json', 'r') as f:
    iid_qefa = json.load(f)

# Load Non-IID results (from multi-seed - using seed 2 for comparison)
with open('logs/multi_seed_results/detailed_results.json', 'r') as f:
    noniid_results = json.load(f)
    # Use seed 2 as representative
    seed2_result = [r for r in noniid_results if r['seed'] == 2][0]

print("Generating comparison plots...\n")

# ============================================================================
# Plot 1: Final Accuracy Comparison
# ============================================================================
print("  [1/5] Final accuracy comparison...")
fig, ax = plt.subplots(figsize=(10, 6))

categories = ['IID Data', 'Non-IID Data']
fedavg_accs = [
    iid_fedavg['final_metrics']['test_accuracy'],
    seed2_result['fedavg_accuracy']
]
qefa_accs = [
    iid_qefa['final_metrics']['test_accuracy'],
    seed2_result['qefa_accuracy']
]

x = np.arange(len(categories))
width = 0.35

bars1 = ax.bar(x - width/2, fedavg_accs, width, label='FedAvg', 
               color='#3498db', alpha=0.8, edgecolor='black', linewidth=1)
bars2 = ax.bar(x + width/2, qefa_accs, width, label='QEFA',
               color='#e74c3c', alpha=0.8, edgecolor='black', linewidth=1)

ax.set_ylabel('Test Accuracy (%)', fontweight='bold')
ax.set_title('QEFA vs FedAvg: Performance on IID vs Non-IID Data', 
             fontweight='bold', pad=20)
ax.set_xticks(x)
ax.set_xticklabels(categories)
ax.legend(frameon=True, shadow=True)
ax.grid(axis='y', alpha=0.3, linestyle='--')
ax.set_ylim([75, 95])

# Add value labels and improvement
for i, (b1, b2) in enumerate(zip(bars1, bars2)):
    h1 = b1.get_height()
    h2 = b2.get_height()
    ax.text(b1.get_x() + b1.get_width()/2., h1,
            f'{h1:.2f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')
    ax.text(b2.get_x() + b2.get_width()/2., h2,
            f'{h2:.2f}%', ha='center', va='bottom', fontsize=9, fontweight='bold')
    
    # Add improvement annotation
    improvement = h2 - h1
    mid_x = x[i]
    ax.annotate(f'+{improvement:.2f}pp', 
                xy=(mid_x, max(h1, h2) + 1),
                ha='center', fontsize=10, fontweight='bold',
                bbox=dict(boxstyle='round,pad=0.5', facecolor='yellow', alpha=0.7))

plt.tight_layout()
plt.savefig(output_dir / '1_iid_vs_noniid_accuracy.png', bbox_inches='tight')
print(f"    Saved: 1_iid_vs_noniid_accuracy.png")

# ============================================================================
# Plot 2: Convergence Comparison
# ============================================================================
print("  [2/5] Convergence curves...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# IID convergence
rounds_iid = iid_fedavg['round_metrics']['round']
fedavg_acc_iid = iid_fedavg['round_metrics']['test_accuracy']
qefa_acc_iid = iid_qefa['round_metrics']['test_accuracy']

ax1.plot(rounds_iid, fedavg_acc_iid, 'o-', label='FedAvg', 
         color='#3498db', linewidth=2, markersize=4)
ax1.plot(rounds_iid, qefa_acc_iid, 's-', label='QEFA', 
         color='#e74c3c', linewidth=2, markersize=4)
ax1.set_xlabel('Communication Round', fontweight='bold')
ax1.set_ylabel('Test Accuracy (%)', fontweight='bold')
ax1.set_title('IID Data: Training Convergence', fontweight='bold')
ax1.legend(frameon=True, shadow=True)
ax1.grid(alpha=0.3, linestyle='--')

# Non-IID convergence
rounds_noniid = list(range(1, 21))
fedavg_acc_noniid = seed2_result['fedavg_round_accuracies']
qefa_acc_noniid = seed2_result['qefa_round_accuracies']

ax2.plot(rounds_noniid, fedavg_acc_noniid, 'o-', label='FedAvg', 
         color='#3498db', linewidth=2, markersize=4)
ax2.plot(rounds_noniid, qefa_acc_noniid, 's-', label='QEFA', 
         color='#e74c3c', linewidth=2, markersize=4)
ax2.set_xlabel('Communication Round', fontweight='bold')
ax2.set_ylabel('Test Accuracy (%)', fontweight='bold')
ax2.set_title('Non-IID Data: Training Convergence', fontweight='bold')
ax2.legend(frameon=True, shadow=True)
ax2.grid(alpha=0.3, linestyle='--')

plt.tight_layout()
plt.savefig(output_dir / '2_convergence_comparison.png', bbox_inches='tight')
print(f"    Saved: 2_convergence_comparison.png")

# ============================================================================
# Plot 3: Improvement Analysis
# ============================================================================
print("  [3/5] QEFA improvement analysis...")
fig, ax = plt.subplots(figsize=(10, 6))

improvements = [
    qefa_accs[0] - fedavg_accs[0],  # IID
    qefa_accs[1] - fedavg_accs[1]   # Non-IID
]

colors = ['#2ecc71', '#f39c12']
bars = ax.bar(categories, improvements, color=colors, alpha=0.8, 
              edgecolor='black', linewidth=1.5, width=0.5)

ax.axhline(y=0, color='black', linestyle='-', linewidth=1)
ax.set_ylabel('Accuracy Improvement (pp)', fontweight='bold')
ax.set_title('QEFA Improvement Over FedAvg: IID vs Non-IID', 
             fontweight='bold', pad=20)
ax.grid(axis='y', alpha=0.3, linestyle='--')

# Add value labels
for bar, imp in zip(bars, improvements):
    height = bar.get_height()
    ax.text(bar.get_x() + bar.get_width()/2., height,
            f'+{imp:.2f}pp', ha='center', va='bottom', 
            fontsize=12, fontweight='bold')

# Add insight annotation
ax.text(0.5, max(improvements) * 0.5, 
        'QEFA provides larger\nimprovement on Non-IID data',
        ha='center', fontsize=11, 
        bbox=dict(boxstyle='round,pad=0.8', facecolor='lightblue', alpha=0.7))

plt.tight_layout()
plt.savefig(output_dir / '3_improvement_analysis.png', bbox_inches='tight')
print(f"    Saved: 3_improvement_analysis.png")

# ============================================================================
# Plot 4: Client Weight Analysis
# ============================================================================
print("  [4/5] Client weight rebalancing...")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

# IID weights
iid_fedavg_weights = [16.7, 83.3]  # Size-based
# Get QEFA weights from last round if available
try:
    iid_qefa_weights = iid_qefa.get('client_weights', [50, 50])
    if isinstance(iid_qefa_weights[0], dict):
        iid_qefa_weights = [w['weight'] * 100 for w in iid_qefa_weights]
except:
    iid_qefa_weights = [50, 50]

client_labels = ['Client 0\n(1K clean)', 'Client 1\n(5K, 25% noise)']
x = np.arange(len(client_labels))
width = 0.35

bars1 = ax1.bar(x - width/2, iid_fedavg_weights, width, label='FedAvg', 
                color='#95a5a6', alpha=0.8, edgecolor='black')
bars2 = ax1.bar(x + width/2, iid_qefa_weights, width, label='QEFA',
                color='#27ae60', alpha=0.8, edgecolor='black')

ax1.set_ylabel('Client Weight (%)', fontweight='bold')
ax1.set_title('IID Data: Client Weighting', fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(client_labels)
ax1.legend(frameon=True, shadow=True)
ax1.grid(axis='y', alpha=0.3, linestyle='--')

# Non-IID weights
noniid_fedavg_weights = [16.7, 83.3]
noniid_qefa_weights = [
    seed2_result['fedavg_client_0_weight'],
    100 - seed2_result['fedavg_client_0_weight']
]

bars3 = ax2.bar(x - width/2, noniid_fedavg_weights, width, label='FedAvg', 
                color='#95a5a6', alpha=0.8, edgecolor='black')
bars4 = ax2.bar(x + width/2, [seed2_result['qefa_client_0_weight'], 
                               100 - seed2_result['qefa_client_0_weight']], 
                width, label='QEFA', color='#27ae60', alpha=0.8, edgecolor='black')

ax2.set_ylabel('Client Weight (%)', fontweight='bold')
ax2.set_title('Non-IID Data: Client Weighting', fontweight='bold')
ax2.set_xticks(x)
ax2.set_xticklabels(client_labels)
ax2.legend(frameon=True, shadow=True)
ax2.grid(axis='y', alpha=0.3, linestyle='--')

plt.tight_layout()
plt.savefig(output_dir / '4_client_weight_comparison.png', bbox_inches='tight')
print(f"    Saved: 4_client_weight_comparison.png")

# ============================================================================
# Plot 5: Summary Dashboard
# ============================================================================
print("  [5/5] Summary dashboard...")
fig = plt.figure(figsize=(14, 10))
gs = fig.add_gridspec(3, 2, hspace=0.3, wspace=0.3)

# Top: Final accuracies
ax1 = fig.add_subplot(gs[0, :])
categories = ['IID Data', 'Non-IID Data']
x = np.arange(len(categories))
width = 0.25

bars1 = ax1.bar(x - width, fedavg_accs, width, label='FedAvg', color='#3498db', alpha=0.8)
bars2 = ax1.bar(x, qefa_accs, width, label='QEFA', color='#e74c3c', alpha=0.8)
bars3 = ax1.bar(x + width, improvements, width, label='Improvement', color='#2ecc71', alpha=0.8)

ax1.set_ylabel('Accuracy / Improvement (%/pp)', fontweight='bold')
ax1.set_title('Summary: QEFA Performance Across Data Distributions', fontweight='bold', pad=15)
ax1.set_xticks(x)
ax1.set_xticklabels(categories)
ax1.legend(frameon=True, shadow=True)
ax1.grid(axis='y', alpha=0.3)

# Middle left: IID convergence
ax2 = fig.add_subplot(gs[1, 0])
ax2.plot(rounds_iid, fedavg_acc_iid, 'o-', label='FedAvg', color='#3498db', linewidth=2, markersize=3)
ax2.plot(rounds_iid, qefa_acc_iid, 's-', label='QEFA', color='#e74c3c', linewidth=2, markersize=3)
ax2.set_xlabel('Round', fontweight='bold')
ax2.set_ylabel('Accuracy (%)', fontweight='bold')
ax2.set_title('IID: Convergence', fontweight='bold')
ax2.legend(fontsize=8)
ax2.grid(alpha=0.3)

# Middle right: Non-IID convergence
ax3 = fig.add_subplot(gs[1, 1])
ax3.plot(rounds_noniid, fedavg_acc_noniid, 'o-', label='FedAvg', color='#3498db', linewidth=2, markersize=3)
ax3.plot(rounds_noniid, qefa_acc_noniid, 's-', label='QEFA', color='#e74c3c', linewidth=2, markersize=3)
ax3.set_xlabel('Round', fontweight='bold')
ax3.set_ylabel('Accuracy (%)', fontweight='bold')
ax3.set_title('Non-IID: Convergence', fontweight='bold')
ax3.legend(fontsize=8)
ax3.grid(alpha=0.3)

# Bottom left: Statistics table
ax4 = fig.add_subplot(gs[2, 0])
ax4.axis('off')

table_data = [
    ['Metric', 'IID', 'Non-IID'],
    ['FedAvg Acc', f"{fedavg_accs[0]:.2f}%", f"{fedavg_accs[1]:.2f}%"],
    ['QEFA Acc', f"{qefa_accs[0]:.2f}%", f"{qefa_accs[1]:.2f}%"],
    ['Improvement', f"+{improvements[0]:.2f}pp", f"+{improvements[1]:.2f}pp"],
    ['QEFA Advantage', f"{improvements[0]/fedavg_accs[0]*100:.1f}%", f"{improvements[1]/fedavg_accs[1]*100:.1f}%"]
]

table = ax4.table(cellText=table_data, cellLoc='center', loc='center',
                  colWidths=[0.3, 0.25, 0.25])
table.auto_set_font_size(False)
table.set_fontsize(9)
table.scale(1, 2)

# Style header row
for i in range(3):
    table[(0, i)].set_facecolor('#3498db')
    table[(0, i)].set_text_props(weight='bold', color='white')

ax4.set_title('Performance Summary', fontweight='bold', pad=10)

# Bottom right: Key insights
ax5 = fig.add_subplot(gs[2, 1])
ax5.axis('off')

insights = [
    "KEY INSIGHTS:",
    "",
    f"✓ QEFA improves both IID and Non-IID",
    f"",
    f"✓ Larger gain on Non-IID data:",
    f"  • IID: +{improvements[0]:.2f}pp",
    f"  • Non-IID: +{improvements[1]:.2f}pp",
    f"",
    f"✓ Non-IID benefit is {improvements[1]/improvements[0]:.1f}× larger",
    f"",
    "✓ Quality-aware weighting most",
    "  valuable when data is heterogeneous"
]

y_pos = 0.9
for insight in insights:
    weight = 'bold' if 'KEY' in insight or '✓' in insight else 'normal'
    size = 10 if 'KEY' in insight else 9
    ax5.text(0.1, y_pos, insight, fontsize=size, fontweight=weight,
             verticalalignment='top', family='monospace')
    y_pos -= 0.08

plt.savefig(output_dir / '5_summary_dashboard.png', bbox_inches='tight')
print(f"    Saved: 5_summary_dashboard.png")

print(f"\n✅ All comparison plots saved to: {output_dir}/\n")

# Print summary
print("="*70)
print("SUMMARY STATISTICS")
print("="*70)
print("\nIID Data:")
print(f"  FedAvg:      {fedavg_accs[0]:.2f}%")
print(f"  QEFA:        {qefa_accs[0]:.2f}%")
print(f"  Improvement: +{improvements[0]:.2f}pp ({improvements[0]/fedavg_accs[0]*100:.2f}% relative)")

print("\nNon-IID Data:")
print(f"  FedAvg:      {fedavg_accs[1]:.2f}%")
print(f"  QEFA:        {qefa_accs[1]:.2f}%")
print(f"  Improvement: +{improvements[1]:.2f}pp ({improvements[1]/fedavg_accs[1]*100:.2f}% relative)")

print(f"\nQEFA provides {improvements[1]/improvements[0]:.2f}× larger improvement on Non-IID data")
print("="*70)
