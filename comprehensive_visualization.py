import json
import matplotlib.pyplot as plt
import numpy as np
import os

def load_json(filename):
    """Load JSON results file"""
    if os.path.exists(filename):
        with open(filename, 'r') as f:
            return json.load(f)
    return None

def plot_sisa_results():
    """Plot SISA training results"""
    results = load_json('sisa_results.json')
    if not results:
        print("SISA results not found")
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # Shard accuracies
    shard_accs = results['shard_accuracies']
    axes[0].bar(range(len(shard_accs)), shard_accs, color='steelblue', alpha=0.7)
    axes[0].axhline(y=results['avg_shard_accuracy'], color='r', linestyle='--', label='Average')
    axes[0].set_xlabel('Shard Index')
    axes[0].set_ylabel('Accuracy')
    axes[0].set_title('SISA: Individual Shard Accuracies')
    axes[0].legend()
    axes[0].grid(axis='y', alpha=0.3)
    
    # Comparison: Individual vs Aggregated
    categories = ['Avg Shard\nAccuracy', 'Aggregated\nModel Accuracy']
    values = [results['avg_shard_accuracy'], results['aggregated_accuracy']]
    axes[1].bar(categories, values, color=['steelblue', 'darkgreen'], alpha=0.7)
    axes[1].set_ylabel('Accuracy')
    axes[1].set_title('SISA: Aggregation Effect')
    axes[1].set_ylim([0, 1])
    for i, v in enumerate(values):
        axes[1].text(i, v + 0.02, f'{v:.4f}', ha='center', fontweight='bold')
    axes[1].grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('sisa_results.png', dpi=300, bbox_inches='tight')
    print("Saved: sisa_results.png")
    plt.close()

def plot_dp_results():
    """Plot Differential Privacy results"""
    results = load_json('dp_results.json')
    if not results:
        print("DP results not found")
        return
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    epsilons = sorted([float(k) for k in results.keys()])
    accuracies = [results[str(eps)] for eps in epsilons]
    
    ax.plot(epsilons, accuracies, marker='o', linewidth=2, markersize=8, color='darkblue')
    ax.set_xlabel('Privacy Budget (ε)', fontsize=12)
    ax.set_ylabel('Model Accuracy', fontsize=12)
    ax.set_title('Differential Privacy: Accuracy vs Privacy Budget', fontsize=14)
    ax.grid(True, alpha=0.3)
    ax.set_ylim([0, 1])
    
    for eps, acc in zip(epsilons, accuracies):
        ax.annotate(f'{acc:.4f}', (eps, acc), textcoords="offset points", 
                   xytext=(0,10), ha='center', fontsize=9)
    
    plt.tight_layout()
    plt.savefig('dp_results.png', dpi=300, bbox_inches='tight')
    print("Saved: dp_results.png")
    plt.close()

def plot_privacy_metrics():
    """Plot privacy metrics (UE, RT, UL)"""
    results = load_json('privacy_metrics.json')
    if not results:
        print("Privacy metrics not found")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # UE (Unlearning Effectiveness)
    ax = axes[0, 0]
    categories = ['Before', 'After']
    values = [results['forget_acc_before'], results['forget_acc_after']]
    colors = ['salmon', 'lightcoral']
    bars = ax.bar(categories, values, color=colors, alpha=0.7, edgecolor='black')
    ax.set_ylabel('Accuracy on Forgotten Data')
    ax.set_title('UE: Unlearning Effectiveness', fontweight='bold')
    ax.set_ylim([0, 1])
    for bar, val in zip(bars, values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
               f'{val:.4f}', ha='center', va='bottom', fontweight='bold')
    ax.text(0.5, 0.5, f'UE = {results["UE"]:.4f}', 
           transform=ax.transAxes, ha='center', va='center',
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5),
           fontsize=12, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    
    # RT (Retain Test)
    ax = axes[0, 1]
    categories = ['Before', 'After']
    values = [results['retain_acc_before'], results['retain_acc_after']]
    colors = ['lightgreen', 'darkgreen']
    bars = ax.bar(categories, values, color=colors, alpha=0.7, edgecolor='black')
    ax.set_ylabel('Accuracy on Retained Data')
    ax.set_title('RT: Retain Test', fontweight='bold')
    ax.set_ylim([0, 1])
    for bar, val in zip(bars, values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
               f'{val:.4f}', ha='center', va='bottom', fontweight='bold')
    ax.text(0.5, 0.5, f'RT = {results["RT"]:.4f}', 
           transform=ax.transAxes, ha='center', va='center',
           bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5),
           fontsize=12, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    
    # UL (Composite Metric)
    ax = axes[1, 0]
    metrics = ['UE', 'RT', 'UL']
    values = [results['UE'], results['RT'], results['UL']]
    colors_list = ['salmon', 'lightgreen', 'gold']
    bars = ax.bar(metrics, values, color=colors_list, alpha=0.7, edgecolor='black')
    ax.set_ylabel('Metric Value')
    ax.set_title('Privacy Metrics Summary', fontweight='bold')
    ax.set_ylim([0, max(values) * 1.2])
    for bar, val in zip(bars, values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.01,
               f'{val:.4f}', ha='center', va='bottom', fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    
    # Retention Loss
    ax = axes[1, 1]
    ax.barh(['Retention Loss'], [results['retention_loss']], color='orange', alpha=0.7, edgecolor='black')
    ax.set_xlabel('Loss Value')
    ax.set_title('Knowledge Retention Loss', fontweight='bold')
    ax.set_xlim([0, 0.5])
    ax.text(results['retention_loss'] + 0.02, 0, f"{results['retention_loss']:.4f}", 
           va='center', fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('privacy_metrics.png', dpi=300, bbox_inches='tight')
    print("Saved: privacy_metrics.png")
    plt.close()

def plot_mia_results():
    """Plot Membership Inference Attack results"""
    results = load_json('mia_results.json')
    if not results:
        print("MIA results not found")
        return
    
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    
    # AUC Comparison
    ax = axes[0]
    stages = ['Before\nUnlearning', 'After\nUnlearning']
    auc_values = [results['confidence_auc_before'], results['confidence_auc_after']]
    colors = ['darkred', 'darkgreen']
    bars = ax.bar(stages, auc_values, color=colors, alpha=0.7, edgecolor='black')
    ax.set_ylabel('AUC Score')
    ax.set_title('Membership Inference Attack: AUC', fontweight='bold')
    ax.set_ylim([0.4, 1.0])
    for bar, val in zip(bars, auc_values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
               f'{val:.4f}', ha='center', va='bottom', fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    
    # Privacy Improvement
    ax = axes[1]
    ax.barh(['Privacy Improvement'], [results['privacy_improvement']], 
           color='darkgreen', alpha=0.7, edgecolor='black')
    ax.set_xlabel('AUC Improvement')
    ax.set_title('MIA Privacy Leakage Reduction', fontweight='bold')
    ax.set_xlim([0, 0.6])
    ax.text(results['privacy_improvement'] + 0.02, 0, 
           f"{results['privacy_improvement']:.4f}", va='center', fontweight='bold')
    ax.text(0.5, 0.5, 'Lower MIA success\n= Better Privacy', 
           transform=ax.transAxes, ha='center', va='center',
           bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.5),
           fontsize=10)
    ax.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('mia_results.png', dpi=300, bbox_inches='tight')
    print("Saved: mia_results.png")
    plt.close()

def plot_unlearning_results():
    """Plot unlearning performance"""
    results = load_json('unlearning_results.json')
    if not results:
        print("Unlearning results not found")
        return
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    
    # Forget set accuracy
    ax = axes[0, 0]
    stages = ['Before', 'After']
    values = [results['forget_acc_before'], results['forget_acc_after']]
    colors = ['lightcoral', 'darkred']
    bars = ax.bar(stages, values, color=colors, alpha=0.7, edgecolor='black')
    ax.set_ylabel('Accuracy')
    ax.set_title('Forget Set (Digit 0): Effectiveness', fontweight='bold')
    ax.set_ylim([0, 1])
    for bar, val in zip(bars, values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
               f'{val:.4f}', ha='center', va='bottom', fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    
    # Retain set accuracy
    ax = axes[0, 1]
    stages = ['Before', 'After']
    values = [results['retain_acc_before'], results['retain_acc_after']]
    colors = ['lightgreen', 'darkgreen']
    bars = ax.bar(stages, values, color=colors, alpha=0.7, edgecolor='black')
    ax.set_ylabel('Accuracy')
    ax.set_title('Retain Set: Knowledge Preservation', fontweight='bold')
    ax.set_ylim([0, 1])
    for bar, val in zip(bars, values):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
               f'{val:.4f}', ha='center', va='bottom', fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    
    # All accuracy comparison
    ax = axes[1, 0]
    stages_all = ['Forget\nBefore', 'Forget\nAfter', 'Retain\nBefore', 'Retain\nAfter', 'Test\nBefore', 'Test\nAfter']
    values_all = [
        results['forget_acc_before'], results['forget_acc_after'],
        results['retain_acc_before'], results['retain_acc_after'],
        results['test_acc_before'], results['test_acc_after']
    ]
    colors_all = ['lightcoral', 'darkred', 'lightgreen', 'darkgreen', 'lightblue', 'darkblue']
    bars = ax.bar(stages_all, values_all, color=colors_all, alpha=0.7, edgecolor='black')
    ax.set_ylabel('Accuracy')
    ax.set_title('Complete Accuracy Overview', fontweight='bold')
    ax.set_ylim([0, 1])
    ax.tick_params(axis='x', rotation=45)
    for bar, val in zip(bars, values_all):
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.02,
               f'{val:.3f}', ha='center', va='bottom', fontsize=8, fontweight='bold')
    ax.grid(axis='y', alpha=0.3)
    
    # Metrics summary
    ax = axes[1, 1]
    ax.axis('off')
    summary_text = f"""
    UNLEARNING METRICS SUMMARY
    {'='*40}
    
    Forget Set Size: {results['forget_set_size']}
    Retain Set Size: {results['retain_set_size']}
    
    UE (Unlearning Effectiveness): {results['UE']:.4f}
    RT (Retain Test): {results['RT']:.4f}
    UL (Unlearn Metric): {results['UL']:.4f}
    
    Retention Loss: {results['retention_loss']:.4f}
    
    {'='*40}
    Interpretation:
    • UE: How much forget accuracy decreased
      (Higher = better unlearning)
    • RT: Accuracy on retained data
      (Higher = better preservation)
    • UL: Composite metric balancing both
      (Higher = better overall)
    """
    ax.text(0.1, 0.5, summary_text, transform=ax.transAxes,
           fontsize=10, verticalalignment='center',
           fontfamily='monospace',
           bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))
    
    plt.tight_layout()
    plt.savefig('unlearning_results.png', dpi=300, bbox_inches='tight')
    print("Saved: unlearning_results.png")
    plt.close()


def plot_amnesiac_results():
    """Plot amnesiac unlearning results"""
    results = load_json('amnesiac_unlearning_results.json')
    if not results:
        print("Amnesiac unlearning results not found")
        return

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Forget accuracy before/after
    values = [results['forget_acc_before'], results['forget_acc_after']]
    axes[0].bar(['Before', 'After'], values, color=['tomato', 'darkred'], alpha=0.8)
    axes[0].set_title('Amnesiac Forget Set Accuracy')
    axes[0].set_ylim([0, 1])
    axes[0].set_ylabel('Accuracy')
    for i, v in enumerate(values):
        axes[0].text(i, v + 0.02, f'{v:.4f}', ha='center', fontweight='bold')
    axes[0].grid(axis='y', alpha=0.3)

    # Retain accuracy before/after
    values = [results['retain_acc_before'], results['retain_acc_after']]
    axes[1].bar(['Before', 'After'], values, color=['lightgreen', 'seagreen'], alpha=0.8)
    axes[1].set_title('Amnesiac Retain Set Accuracy')
    axes[1].set_ylim([0, 1])
    for i, v in enumerate(values):
        axes[1].text(i, v + 0.02, f'{v:.4f}', ha='center', fontweight='bold')
    axes[1].grid(axis='y', alpha=0.3)

    # Test accuracy before/after
    values = [results['test_acc_before'], results['test_acc_after']]
    axes[2].bar(['Before', 'After'], values, color=['skyblue', 'navy'], alpha=0.8)
    axes[2].set_title('Amnesiac Test Accuracy')
    axes[2].set_ylim([0, 1])
    for i, v in enumerate(values):
        axes[2].text(i, v + 0.02, f'{v:.4f}', ha='center', fontweight='bold')
    axes[2].grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig('amnesiac_unlearning_results.png', dpi=300, bbox_inches='tight')
    print("Saved: amnesiac_unlearning_results.png")
    plt.close()


def plot_overall_summary():
    """Create overall summary visualization"""
    fig = plt.figure(figsize=(16, 12))
    gs = fig.add_gridspec(4, 3, hspace=0.3, wspace=0.3)
    
    # Load all results
    sisa_results = load_json('sisa_results.json')
    unlearning_results = load_json('unlearning_results.json')
    amnesiac_results = load_json('amnesiac_unlearning_results.json')
    privacy_metrics = load_json('privacy_metrics.json')
    mia_results = load_json('mia_results.json')
    dp_results = load_json('dp_results.json')
    
    # Title
    fig.suptitle('MNIST Machine Unlearning: Comprehensive Results', 
                fontsize=18, fontweight='bold', y=0.98)
    
    # SISA Results
    if sisa_results:
        ax = fig.add_subplot(gs[0, 0])
        ax.bar(['Avg Shard', 'Aggregated'], 
              [sisa_results['avg_shard_accuracy'], sisa_results['aggregated_accuracy']],
              color=['steelblue', 'darkgreen'], alpha=0.7)
        ax.set_ylabel('Accuracy')
        ax.set_title('SISA Training', fontweight='bold')
        ax.set_ylim([0, 1])
        ax.grid(axis='y', alpha=0.3)
    
    # DP Results
    if dp_results:
        ax = fig.add_subplot(gs[0, 1])
        epsilons = sorted([float(k) for k in dp_results.keys()])
        accs = [dp_results[str(e)] for e in epsilons]
        ax.plot(epsilons, accs, marker='o', color='darkblue', linewidth=2)
        ax.set_xlabel('Privacy Budget (ε)')
        ax.set_ylabel('Accuracy')
        ax.set_title('Differential Privacy', fontweight='bold')
        ax.grid(True, alpha=0.3)
    
    # Privacy Metrics
    if privacy_metrics:
        ax = fig.add_subplot(gs[0, 2])
        metrics = ['UE', 'RT', 'UL']
        values = [privacy_metrics['UE'], privacy_metrics['RT'], privacy_metrics['UL']]
        ax.bar(metrics, values, color=['salmon', 'lightgreen', 'gold'], alpha=0.7)
        ax.set_ylabel('Metric Value')
        ax.set_title('Privacy Metrics', fontweight='bold')
        ax.grid(axis='y', alpha=0.3)
    
    # Unlearning Effectiveness
    if unlearning_results:
        ax = fig.add_subplot(gs[1, 0])
        ax.bar(['Before', 'After'],
              [unlearning_results['forget_acc_before'], unlearning_results['forget_acc_after']],
              color=['lightcoral', 'darkred'], alpha=0.7)
        ax.set_ylabel('Accuracy')
        ax.set_title('Forget Set Accuracy', fontweight='bold')
        ax.set_ylim([0, 1])
        ax.grid(axis='y', alpha=0.3)
    
    # Retention
    if unlearning_results:
        ax = fig.add_subplot(gs[1, 1])
        ax.bar(['Before', 'After'],
              [unlearning_results['retain_acc_before'], unlearning_results['retain_acc_after']],
              color=['lightgreen', 'darkgreen'], alpha=0.7)
        ax.set_ylabel('Accuracy')
        ax.set_title('Retain Set Accuracy', fontweight='bold')
        ax.set_ylim([0, 1])
        ax.grid(axis='y', alpha=0.3)
    
    # MIA Results
    if mia_results:
        ax = fig.add_subplot(gs[1, 2])
        ax.bar(['Before', 'After'],
              [mia_results['confidence_auc_before'], mia_results['confidence_auc_after']],
              color=['darkred', 'darkgreen'], alpha=0.7)
        ax.set_ylabel('AUC Score')
        ax.set_title('Membership Inference Attack', fontweight='bold')
        ax.set_ylim([0.4, 1.0])
        ax.grid(axis='y', alpha=0.3)

    if amnesiac_results:
        ax = fig.add_subplot(gs[2, 2])
        ax.bar(['Forget', 'Retain', 'Test'],
              [amnesiac_results['forget_acc_after'], amnesiac_results['retain_acc_after'], amnesiac_results['test_acc_after']],
              color=['darkred', 'seagreen', 'navy'], alpha=0.8)
        ax.set_ylabel('Accuracy')
        ax.set_title('Amnesiac Unlearning After Accuracy', fontweight='bold')
        ax.set_ylim([0, 1])
        for i, v in enumerate([amnesiac_results['forget_acc_after'], amnesiac_results['retain_acc_after'], amnesiac_results['test_acc_after']]):
            ax.text(i, v + 0.02, f'{v:.4f}', ha='center', fontweight='bold')
        ax.grid(axis='y', alpha=0.3)

    # Summary Text
    ax = fig.add_subplot(gs[3, :])
    ax.axis('off')
    
    summary = "OVERALL SUMMARY\n" + "="*80 + "\n\n"
    
    if sisa_results:
        summary += f"✓ SISA Training: Aggregated accuracy = {sisa_results['aggregated_accuracy']:.4f}\n"
    
    if dp_results:
        summary += f"✓ Differential Privacy: Trained with 3 epsilon values\n"
    
    if unlearning_results:
        summary += f"✓ Selective Unlearning: Forget digit {unlearning_results['forget_digit']}\n"
        summary += f"  - Forget accuracy: {unlearning_results['forget_acc_before']:.4f} → {unlearning_results['forget_acc_after']:.4f}\n"
        summary += f"  - Retain accuracy: {unlearning_results['retain_acc_before']:.4f} → {unlearning_results['retain_acc_after']:.4f}\n"
    
    if privacy_metrics:
        summary += f"✓ Privacy Metrics: UE={privacy_metrics['UE']:.4f}, RT={privacy_metrics['RT']:.4f}, UL={privacy_metrics['UL']:.4f}\n"
    
    if mia_results:
        summary += f"✓ Membership Inference: AUC before={mia_results['confidence_auc_before']:.4f}, after={mia_results['confidence_auc_after']:.4f}\n"
        summary += f"  Privacy improvement: {mia_results['privacy_improvement']:.4f}\n"
    
    if amnesiac_results:
        summary += f"✓ Amnesiac Unlearning: Forget accuracy after={amnesiac_results['forget_acc_after']:.4f}, retain accuracy after={amnesiac_results['retain_acc_after']:.4f}, test accuracy after={amnesiac_results['test_acc_after']:.4f}\n"
        summary += f"  UE={amnesiac_results['UE']:.4f}, RT={amnesiac_results['RT']:.4f}, UL={amnesiac_results['UL']:.4f}\n"
    
    summary += "\n" + "="*80
    summary += "\nAll results and metrics have been computed and visualized successfully!"
    
    ax.text(0.05, 0.5, summary, transform=ax.transAxes,
           fontsize=11, verticalalignment='center', fontfamily='monospace',
           bbox=dict(boxstyle='round', facecolor='lightblue', alpha=0.8))
    
    plt.savefig('overall_summary.png', dpi=300, bbox_inches='tight')
    print("Saved: overall_summary.png")
    plt.close()

def main():
    print("\n" + "="*70)
    print("Generating Visualizations")
    print("="*70)
    
    plot_sisa_results()
    plot_dp_results()
    plot_privacy_metrics()
    plot_mia_results()
    plot_unlearning_results()
    plot_amnesiac_results()
    plot_overall_summary()
    
    print("\n" + "="*70)
    print("All visualizations completed!")
    print("="*70)
    print("\nGenerated files:")
    print("  • sisa_results.png")
    print("  • dp_results.png")
    print("  • privacy_metrics.png")
    print("  • mia_results.png")
    print("  • unlearning_results.png")
    print("  • overall_summary.png")

if __name__ == "__main__":
    main()
