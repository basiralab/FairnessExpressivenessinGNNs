import os
import sys
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from collections import defaultdict
import pandas as pd
import argparse

sys.path.extend([os.path.abspath(p) for p in ["../","../../","../../data"]])

from data.DataUtils import get_dataset_loaders, DATASET_CONFIGS

plt.style.use('seaborn-v0_8')
sns.set_palette("husl")


def get_graph_size_data(graphs):
    num_nodes_list = []
    num_edges_list = []
    
    sample_size = len(graphs)
    indices = np.random.choice(len(graphs), sample_size, replace=False)
    
    for i in indices:
        data = graphs[i]
        num_nodes = data.num_nodes
        num_edges = data.num_edges // 2
        
        num_nodes_list.append(num_nodes)
        num_edges_list.append(num_edges)
    
    return num_nodes_list, num_edges_list


def plot_nodes_distribution(train_nodes, val_nodes, test_nodes, dataset_name):
    plt.figure(figsize=(10, 6))
    
    plt.hist(train_nodes, bins=30, alpha=0.7, label='Train', density=True)
    plt.hist(val_nodes, bins=30, alpha=0.7, label='Val', density=True)
    plt.hist(test_nodes, bins=30, alpha=0.7, label='Test', density=True)
    
    plt.xlabel('Number of Nodes')
    plt.ylabel('Density')
    plt.title(f'{dataset_name.upper()}: Node Distribution')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    train_mean = np.mean(train_nodes)
    train_std = np.std(train_nodes)
    plt.axvline(train_mean, color='blue', linestyle='--', alpha=0.8)
    
    stats_text = f"""
        Train mean ={train_mean:.1f}, std={train_std:.1f}
        Val mean ={np.mean(val_nodes):.1f}, std={np.std(val_nodes):.1f}
        Test mean ={np.mean(test_nodes):.1f}, std={np.std(test_nodes):.1f}
    """
    
    plt.text(0.7, 0.8, stats_text, transform=plt.gca().transAxes, 
             bbox=dict(boxstyle="round,pad=0.3", facecolor='wheat', alpha=0.8),
             verticalalignment='top')
    
    plt.tight_layout()
    filename = f"{dataset_name}_nodes_distribution.png"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Nodes distribution saved to: {filename}")


def plot_edges_distribution(train_edges, val_edges, test_edges, dataset_name):
    plt.figure(figsize=(10, 6))
    
    plt.hist(train_edges, bins=30, alpha=0.7, label='Train', density=True)
    plt.hist(val_edges, bins=30, alpha=0.7, label='Val', density=True)
    plt.hist(test_edges, bins=30, alpha=0.7, label='Test', density=True)
    
    plt.xlabel('Number of Edges')
    plt.ylabel('Density')
    plt.title(f'{dataset_name.upper()}: Edge Distribution')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    train_mean = np.mean(train_edges)
    train_std = np.std(train_edges)
    plt.axvline(train_mean, color='blue', linestyle='--', alpha=0.8)
    
    stats_text = f"""
        Train mean={train_mean:.1f}, std={train_std:.1f}
        Val mean={np.mean(val_edges):.1f}, std={np.std(val_edges):.1f}
        Test mean={np.mean(test_edges):.1f}, std={np.std(test_edges):.1f}
    """
    
    plt.text(0.7, 0.8, stats_text, transform=plt.gca().transAxes, 
             bbox=dict(boxstyle="round,pad=0.3", facecolor='wheat', alpha=0.8),
             verticalalignment='top')
    
    plt.tight_layout()
    filename = f"{dataset_name}_edges_distribution.png"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Edges distribution saved to: {filename}")


def collect_scaffold_data(train_ds, val_ds, test_ds):
    scaffold_list = []
    train_idx = []
    val_idx = []
    test_idx = []
    
    current_idx = 0
    
    def _get_scaffold_safe(dataset, i):
        try:
            data = dataset[i]
            if hasattr(data, 'global_idx'):
                mol_idx = data.global_idx.item()
                return dataset.get_scaffold(mol_idx)
            else:
                return getattr(data, 'scaffold', None)
        except:
            return None
    
    for i in range(len(train_ds)):
        scaffold = _get_scaffold_safe(train_ds, i)
        scaffold_list.append(scaffold)
        train_idx.append(current_idx)
        current_idx += 1
    
    for i in range(len(val_ds)):
        scaffold = _get_scaffold_safe(val_ds, i)
        scaffold_list.append(scaffold)
        val_idx.append(current_idx)
        current_idx += 1
    
    for i in range(len(test_ds)):
        scaffold = _get_scaffold_safe(test_ds, i)
        scaffold_list.append(scaffold)
        test_idx.append(current_idx)
        current_idx += 1
    
    return scaffold_list, train_idx, val_idx, test_idx


def plot_scaffold_frequency_histogram(scaffold_list, train_idx, val_idx, test_idx, dataset_name):
    train_set = set(train_idx)
    val_set = set(val_idx)
    test_set = set(test_idx)
    
    scaffold_groups = defaultdict(list)
    for idx, scaffold in enumerate(scaffold_list):
        if scaffold is not None:
            scaffold_groups[scaffold].append(idx)
    
    scaffold_data = []
    for scaffold, members in scaffold_groups.items():
        members_set = set(members)
        scaffold_freq = len(members)
        
        train_count = len(members_set & train_set)
        val_count = len(members_set & val_set)
        test_count = len(members_set & test_set)
        
        if train_count > 0:
            scaffold_data.append({
                'scaffold_frequency': scaffold_freq,
                'split': 'Train',
                'molecule_count': train_count,
                'scaffold': scaffold
            })
        if val_count > 0:
            scaffold_data.append({
                'scaffold_frequency': scaffold_freq,
                'split': 'Validation',
                'molecule_count': val_count,
                'scaffold': scaffold
            })
        if test_count > 0:
            scaffold_data.append({
                'scaffold_frequency': scaffold_freq,
                'split': 'Test',
                'molecule_count': test_count,
                'scaffold': scaffold
            })
    
    if not scaffold_data:
        print(f"No scaffold data found for {dataset_name}")
        return
    
    df = pd.DataFrame(scaffold_data)

    plt.figure(figsize=(12, 6))
    colors = {'Train': '#2E86AB', 'Validation': '#A23B72', 'Test': '#F18F01'}
    
    max_freq = df['scaffold_frequency'].max()
    if max_freq > 1:
        bins = np.logspace(0, np.log10(max_freq), min(30, max_freq))
        use_log = True
    else:
        bins = [0.5, 1.5]
        use_log = False
    
    for split in ['Train', 'Validation', 'Test']:
        split_data = df[df['split'] == split]['scaffold_frequency']
        if len(split_data) > 0:
            plt.hist(split_data, bins=bins, alpha=0.7, label=split, 
                    color=colors[split], density=True)
    
    if use_log and max_freq > 1:
        plt.xscale('log')
    
    plt.xlabel('Scaffold Frequency (molecules per scaffold)')
    plt.ylabel('Density')
    plt.title(f'{dataset_name.upper()}: Scaffold Frequency Distribution Across Splits')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    total_scaffolds = len(scaffold_groups)
    total_molecules = len([s for s in scaffold_list if s is not None])
    avg_freq = total_molecules / total_scaffolds if total_scaffolds > 0 else 0
    
    stats_text = f"""
        Total scaffolds: {total_scaffolds}
        Total molecules: {total_molecules}
        Avg molecules/scaffold: {avg_freq:.2f}
    """
    
    plt.text(0.02, 0.98, stats_text, transform=plt.gca().transAxes, bbox=dict(boxstyle="round,pad=0.3", facecolor='lightblue', alpha=0.8), verticalalignment='top')
    
    plt.tight_layout()
    filename = f"{dataset_name}_scaffold_frequency_histogram.png"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Scaffold frequency histogram saved to: {filename}")


def get_target_values(dataset):
    sample_size = len(dataset)
    indices = np.random.choice(len(dataset), sample_size, replace=False)
    
    targets = []
    for i in indices:
        data = dataset[i]
        if hasattr(data, 'y') and data.y is not None:
            if data.y.numel() == 1:
                target = data.y.item()
            else:
                target = data.y.flatten()[0].item()
            targets.append(target)
    
    return targets


def _plot_binary_dist(dataset_name, train_targets, val_targets, test_targets):
    labels = ['Negative (0)', 'Positive (1)']
        
    train_counts = [train_targets.count(0), train_targets.count(1)]
    val_counts = [val_targets.count(0), val_targets.count(1)]
    test_counts = [test_targets.count(0), test_targets.count(1)]
    
    train_props = [c/len(train_targets) for c in train_counts] if train_targets else [0, 0]
    val_props = [c/len(val_targets) for c in val_counts] if val_targets else [0, 0]
    test_props = [c/len(test_targets) for c in test_counts] if test_targets else [0, 0]
    
    x = np.arange(len(labels))
    width = 0.25
    
    plt.bar(x - width, train_props, width, label='Train', alpha=0.8)
    plt.bar(x, val_props, width, label='Val', alpha=0.8)
    plt.bar(x + width, test_props, width, label='Test', alpha=0.8)
    
    plt.xlabel('Target Class')
    plt.ylabel('Proportion')
    plt.title(f'{dataset_name.upper()}: Target Distribution (Binary)')
    plt.xticks(x, labels)
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    train_pos_rate = np.mean(train_targets) if train_targets else 0
    val_pos_rate = np.mean(val_targets) if val_targets else 0
    test_pos_rate = np.mean(test_targets) if test_targets else 0
    
    stats_text = f"""
    Positive Rate:
        Train: {train_pos_rate:.3f} ({train_counts[1]}/{len(train_targets)})
        Val: {val_pos_rate:.3f} ({val_counts[1]}/{len(val_targets)})
        Test: {test_pos_rate:.3f} ({test_counts[1]}/{len(test_targets)})
    """
    
    plt.text(0.02, 0.98, stats_text, transform=plt.gca().transAxes, bbox=dict(boxstyle="round,pad=0.3", facecolor='lightblue', alpha=0.8), verticalalignment='top')

    plt.tight_layout()
    filename = f"{dataset_name}_target_distribution.png"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Target distribution saved to: {filename}")


def _plot_normal_dist(dataset_name, train_targets, val_targets, test_targets):
    plt.hist(train_targets, bins=50, alpha=0.7, label='Train', density=True)
    plt.hist(val_targets, bins=50, alpha=0.7, label='Val', density=True)
    plt.hist(test_targets, bins=50, alpha=0.7, label='Test', density=True)
    
    plt.xlabel('Target Value')
    plt.ylabel('Density')
    plt.title(f'{dataset_name.upper()}: Target Distribution (Continuous)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    train_mean = np.mean(train_targets)
    train_std = np.std(train_targets)
    plt.axvline(train_mean, color='blue', linestyle='--', alpha=0.8)
    
    stats_text = f"""
        Train mean={train_mean:.3f}, std={train_std:.3f}
        Val mean={np.mean(val_targets):.3f}, std={np.std(val_targets):.3f}
        Test mean={np.mean(test_targets):.3f}, std={np.std(test_targets):.3f}
    """
    
    plt.text(0.7, 0.8, stats_text, transform=plt.gca().transAxes, bbox=dict(boxstyle="round,pad=0.3", facecolor='wheat', alpha=0.8), verticalalignment='top')

    plt.tight_layout()
    filename = f"{dataset_name}_target_distribution.png"
    plt.savefig(filename, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"Target distribution saved to: {filename}")


def plot_target_distribution(train_targets, val_targets, test_targets, dataset_name):
    all_targets = train_targets + val_targets + test_targets
    unique_values = set(all_targets)
    
    is_binary = unique_values.issubset({0, 1, 0.0, 1.0})
    
    plt.figure(figsize=(10, 6))
    
    if is_binary:
        _plot_binary_dist(dataset_name, train_targets, val_targets, test_targets)
    else:
        _plot_normal_dist(dataset_name, train_targets, val_targets, test_targets)


def load_dataset_from_loaders(dataset_name, root, seed=42):
    loaders = get_dataset_loaders(
        ds_name=dataset_name,
        root=root,
        seed=seed,
        base_only=True
    )

    train_ds = loaders['train'].dataset
    val_ds = loaders['val'].dataset
    test_ds = loaders['test'].dataset
    
    return train_ds, val_ds, test_ds


def analyze_dataset(dataset_name):
    root = f"../../data/{dataset_name}"
    seed = 42
    
    print("="*60)
    print(f"{dataset_name.upper()} Dataset Analysis")
    print("="*60)
    
    train_ds, val_ds, test_ds = load_dataset_from_loaders(dataset_name, root, seed)
    
    print("\n" + "="*50)
    print("Graph Topological Analysis")
    print("="*50)
    
    train_nodes, train_edges = get_graph_size_data(train_ds)
    val_nodes, val_edges = get_graph_size_data(val_ds)
    test_nodes, test_edges = get_graph_size_data(test_ds)
    
    plot_nodes_distribution(train_nodes, val_nodes, test_nodes, dataset_name)
    plot_edges_distribution(train_edges, val_edges, test_edges, dataset_name)
    
    print("\n" + "="*50)
    print("Target Distribution Analysis")
    print("="*50)
    
    train_targets = get_target_values(train_ds)
    val_targets = get_target_values(val_ds)
    test_targets = get_target_values(test_ds)
    
    plot_target_distribution(train_targets, val_targets, test_targets, dataset_name)
    
    print("\n" + "="*50)
    print("Scaffold Frequency Analysis")
    print("="*50)
    
    scaffold_list, train_idx, val_idx, test_idx = collect_scaffold_data(train_ds, val_ds, test_ds)
    plot_scaffold_frequency_histogram(scaffold_list, train_idx, val_idx, test_idx, dataset_name)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--dataset', '-d', type=str, required=True, choices=list(DATASET_CONFIGS.keys()), help='Dataset name')
    
    args = parser.parse_args()
    
    analyze_dataset(args.dataset)


if __name__ == "__main__":
    main()
