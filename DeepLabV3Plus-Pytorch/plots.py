import os
import matplotlib.pyplot as plt
import re
import pandas as pd

# 1) Methods list and method → marker mapping
METHODS = ['Coreset', 'Random', 'Entropy', 'Kmeans', 'MCD', 'KmeansMCD', 'BADGE', 'BALD']

METHOD_MARKERS = {
    'Random': 'o',
    'Coreset': 's',
    'Entropy': '^',
    'Kmeans': 'D',
    'MCD': 'v',
    'KmeansMCD': 'x',
    'BADGE': '<',
    'BALD': '>'
}

# NEW: method → line style
METHOD_LINESTYLES = {
    'Random': '-',
    'Coreset': '--',
    'Entropy': '-.',
    'Kmeans': ':',
    'MCD': (0, (3, 1, 1, 1)),
    'KmeansMCD': (0, (5, 5)),
    'BADGE': '-',
    'BALD': '--'
}

# 2) Classes for each dataset
classes_dresden = [
    'background', 'abdominal_wall', 'colon', 'inferior_mesenteric_artery', 'intestinal_veins', 'liver',
    'pancreas', 'small_intestine', 'spleen', 'stomach', 'ureter', 'vesicular_glands'
]
classes_endoscapes = [
    'background', 'cystic_plate', 'calot_triangle', 'cystic_artery', 'cystic_duct',
    'gallbladder', 'tool'
]
classes_cholec_seg8k = [
    'background', 'abdominal wall', 'liver', 'gastrointestinal tract', 'fat',
    'grasper', 'connective tissue', 'blood', 'cystic duct', 'l-hook electrocautery',
    'gallbladder', 'hepatic vein', 'liver ligament'
]
classes_pipac = [
    'background', "AW","CC","FL","GB","GO","LHD","LL","RHD","RL", "SI", "SPL", "ST", "UJ"
]
classes_robotic = [
    'background-tissue', "instrument-shaft","instrument-clasper","instrument-wrist","kidney-parenchyma",
    "covered-kidney","thread","clamps","suction-instrument", "small-intestine"
]

DATASET_CLASSES = {
    'Dresden': classes_dresden,
    'Endoscapes': classes_endoscapes,
    'CholecSeg8k': classes_cholec_seg8k,
    'Pipac': classes_pipac,
    'Endovis': classes_robotic
}

# 3) Plot mode option: 'avg' or 'range'
PLOT_MODE = 'avg'  # or 'range'

def parse_log_file(log_file_path):
    mean_acc_pattern = re.compile(r"Mean Acc:\s+(\d+\.\d+)")
    mean_iou_pattern = re.compile(r"Mean IoU:\s+(\d+\.\d+)")
    class_line_pattern = re.compile(r"^\s+(.*?):\s+(\d+\.\d+)$")

    mean_acc = None
    mean_iou = None
    class_acc = {}
    class_iou = {}

    in_class_accuracy_section = False
    in_class_iou_section = False

    with open(log_file_path, 'r') as f:
        for line in f:
            line = line.rstrip()

            # Mean Acc
            ma_match = mean_acc_pattern.search(line)
            if ma_match:
                mean_acc = float(ma_match.group(1)) * 100.0

            # Mean IoU
            miou_match = mean_iou_pattern.search(line)
            if miou_match:
                mean_iou = float(miou_match.group(1)) * 100.0

            # Check sections
            if line.startswith("Class Accuracy:"):
                in_class_accuracy_section = True
                in_class_iou_section = False
                continue
            if line.startswith("Class IoU:"):
                in_class_iou_section = True
                in_class_accuracy_section = False
                continue

            # Parse class lines
            if in_class_accuracy_section:
                ca_match = class_line_pattern.match(line)
                if ca_match:
                    class_name = ca_match.group(1).strip()
                    val = float(ca_match.group(2)) * 100.0
                    class_acc[class_name] = val

            if in_class_iou_section:
                ci_match = class_line_pattern.match(line)
                if ci_match:
                    class_name = ci_match.group(1).strip()
                    val = float(ci_match.group(2)) * 100.0
                    class_iou[class_name] = val

    return mean_acc, mean_iou, class_acc, class_iou

def collect_results(base_dir='results_50'):
    data = {}
    all_dirs = [d for d in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, d))]

    for folder_name in all_dirs:
        path = os.path.join(base_dir, folder_name)

        # Parse dataset name and run index
        if "_" in folder_name:
            parts = folder_name.split("_")
            base_dataset = "_".join(parts[:-1])
            try:
                run_idx = int(parts[-1])
            except ValueError:
                run_idx = 1
        else:
            base_dataset = folder_name
            run_idx = 1

        if base_dataset not in data:
            data[base_dataset] = {}
        if run_idx not in data[base_dataset]:
            data[base_dataset][run_idx] = {}

        for method in METHODS:
            method_path = os.path.join(path, method)
            if not os.path.isdir(method_path):
                continue

            if method not in data[base_dataset][run_idx]:
                data[base_dataset][run_idx][method] = {}

            cycle_dirs = sorted(
                [d for d in os.listdir(method_path) 
                 if os.path.isdir(os.path.join(method_path, d)) and (d.startswith('init') or d.startswith('cycle_'))],
                key=lambda x: (x == 'init', x)
            )

            for cdir in cycle_dirs:
                log_file = os.path.join(method_path, cdir, 'log.txt')
                if not os.path.isfile(log_file):
                    continue
                mean_acc, mean_iou, class_acc, class_iou = parse_log_file(log_file)

                if cdir == 'init':
                    cycle_num = 0
                else:
                    cycle_num = int(cdir.split('_')[1])

                data[base_dataset][run_idx][method][cycle_num] = {
                    'Mean Acc': mean_acc,
                    'Mean IoU': mean_iou,
                    'class_acc': class_acc,
                    'class_iou': class_iou
                }

    return data

def gather_runs_for_metric(data, base_dataset, method, metric_type, metric_name):
    cycle_dict = {}
    # data[base_dataset] -> {run_idx -> {method -> {cycle_num -> {...}}}}
    for run_idx in sorted(data[base_dataset].keys()):
        if method not in data[base_dataset][run_idx]:
            continue
        
        for cycle_num, metrics in data[base_dataset][run_idx][method].items():
            if metric_type in ['Mean Acc', 'Mean IoU']:
                val = metrics[metric_name]
            else:
                val = metrics[metric_type].get(metric_name, None)

            if val is not None:
                cycle_dict.setdefault(cycle_num, []).append(val)
    return cycle_dict

def save_average_results_as_table(data, dataset, metric_type, output_dir):
    """
    Save the average results for a given metric type (e.g., 'Mean Acc', 'Mean IoU')
    in a table format. Rows are methods, and columns are cycles.
    """
    results = {}

    for method in METHODS:
        cycle_dict = gather_runs_for_metric(data, dataset, method, metric_type, metric_type)
        if not cycle_dict:
            continue

        avg_values = []
        for cycle_num in sorted(cycle_dict.keys()):
            vals = cycle_dict[cycle_num]
            avg_values.append(round(sum(vals) / len(vals), 2))  # Average for the cycle

        results[method] = avg_values

    # Convert to DataFrame
    df = pd.DataFrame.from_dict(results, orient='index', columns=[f'Cycle {i}' for i in range(len(avg_values))])

    # Save to CSV
    os.makedirs(output_dir, exist_ok=True)
    output_path = os.path.join(output_dir, f"{dataset}_{metric_type.replace(' ', '_')}_table.csv")
    df.to_csv(output_path)
    print(f"Saved average results table to {output_path}")

def plot_metric_for_dataset(data, dataset, metric, plot_dir):
    is_general_metric = metric in ['Mean Acc', 'Mean IoU']

    if is_general_metric:
        metric_type = metric
        plt.figure(figsize=(4, 2))  # Adjusted the figure size to shorten width
        found_data = False
        
        for method in METHODS:
            cycle_dict = gather_runs_for_metric(data, dataset, method, metric_type, metric)
            if not cycle_dict:
                continue

            all_cycles = sorted(cycle_dict.keys())
            if not all_cycles:
                continue

            means = []
            mins = []
            maxs = []
            for c in all_cycles:
                vals = cycle_dict[c]
                means.append(sum(vals)/len(vals))  # AVERAGE across all runs
                mins.append(min(vals))
                maxs.append(max(vals))

            marker_style = METHOD_MARKERS.get(method, 'o')
            line_style = METHOD_LINESTYLES.get(method, '-')  # <-- Use line style here

            if PLOT_MODE == 'avg':
                plt.plot(all_cycles, means, marker=marker_style, linestyle=line_style, label=method, linewidth=0.9, markersize=5)
            else:  # 'range'
                plt.plot(all_cycles, means, marker=marker_style, linestyle=line_style, label=method, linewidth=0.9, markersize=5)
                plt.fill_between(all_cycles, mins, maxs, alpha=0.2)

            found_data = True

        if found_data:
            # plt.title(f'{metric} for Different Methods vs. Cycles (Dataset: {dataset})', fontsize=10)
            plt.xlabel('Cycles', fontsize=10)  # Increased font size for x-axis label
            plt.ylabel(f'{metric} (%)', fontsize=10)  # Increased font size for y-axis label
            combined_cycles = sorted({c for m in METHODS
                                        for c in gather_runs_for_metric(data, dataset, m, metric_type, metric).keys()})

            # Map cycles to "initial", "cycle 1", "cycle 2", etc.
            x_labels = ['Initial'] + [f'Cycle {i}' for i in range(1, max(combined_cycles) + 1)]
            plt.xticks(ticks=combined_cycles, labels=x_labels, fontsize=8)  # Adjusted font size for ticks
            plt.yticks(fontsize=8)  # Adjusted font size for y-axis ticks

            plt.grid(True, linestyle='--', alpha=0.5)
            plt.legend(loc='lower right', fontsize=6)  # Moved legend to bottom right and increased font size
            plt.tight_layout()
            save_path = os.path.join(plot_dir, f"{dataset}_{metric.replace(' ', '_')}.png")
            plt.subplots_adjust(left=0.01, right=0.99, top=0.99, bottom=0.01)  
            plt.savefig(save_path, dpi=600, bbox_inches='tight')  # Save high-quality image
            plt.savefig(save_path.replace('.png', '.svg'), format='svg', bbox_inches='tight')  # Save SVG format
        plt.close()

    else:
        # It's a class metric → two separate plots: class_acc and class_iou
        for sub_metric in ['class_acc', 'class_iou']:
            plt.figure(figsize=(10, 6))  # Adjusted the figure size to shorten width
            found_data = False

            for method in METHODS:
                cycle_dict = gather_runs_for_metric(data, dataset, method, sub_metric, metric)
                if not cycle_dict:
                    continue

                all_cycles = sorted(cycle_dict.keys())
                if not all_cycles:
                    continue

                means = []
                mins = []
                maxs = []
                for c in all_cycles:
                    vals = cycle_dict[c]
                    means.append(sum(vals)/len(vals))  # AVERAGE across all runs
                    mins.append(min(vals))
                    maxs.append(max(vals))

                marker_style = METHOD_MARKERS.get(method, 'o')
                line_style = METHOD_LINESTYLES.get(method, '-')

                if PLOT_MODE == 'avg':
                    plt.plot(all_cycles, means, marker=marker_style, linestyle=line_style, label=method)
                else:
                    plt.plot(all_cycles, means, marker=marker_style, linestyle=line_style, label=method)
                    plt.fill_between(all_cycles, mins, maxs, alpha=0.2)

                found_data = True

            if found_data:
                metric_label = 'Accuracy' if sub_metric == 'class_acc' else 'IoU'
                plt.title(f'Class {metric_label} for "{metric}" vs. Cycles (Dataset: {dataset})')
                plt.xlabel('Cycles', fontsize=14)  # Increased font size for x-axis label
                plt.ylabel(f'Class {metric_label} (%)', fontsize=14)  # Increased font size for y-axis label

                combined_cycles = sorted({c for m in METHODS 
                                            for c in gather_runs_for_metric(data, dataset, m, sub_metric, metric).keys()})
                x_labels = ['Initial'] + [f'Cycle {i}' for i in range(1, max(combined_cycles) + 1)]
                plt.xticks(ticks=combined_cycles, labels=x_labels, fontsize=12)  # Adjusted font size for ticks
                plt.yticks(fontsize=12)  # Adjusted font size for y-axis ticks

                plt.grid(True, linestyle='--', alpha=0.5)
                plt.legend(loc='lower right', fontsize=12)  # Moved legend to bottom right and increased font size
                plt.tight_layout()
                save_path = os.path.join(plot_dir, f"{dataset}_{sub_metric}_{metric.replace(' ', '_')}.png")
                plt.savefig(save_path, dpi=600)  # Save high-quality image
                plt.savefig(save_path.replace('.png', '.svg'), format='svg')  # Save SVG format
            plt.close()

def main():
    data = collect_results('results_50')
    os.makedirs('plots', exist_ok=True)

    for dataset in data:
        dataset_plot_dir = os.path.join('plots', dataset)
        os.makedirs(dataset_plot_dir, exist_ok=True)

        dataset_classes = DATASET_CLASSES.get(dataset, [])

        # Plot Mean Acc and Mean IoU
        plot_metric_for_dataset(data, dataset, 'Mean Acc', dataset_plot_dir)
        plot_metric_for_dataset(data, dataset, 'Mean IoU', dataset_plot_dir)

        # Save tables for Mean Acc and Mean IoU
        save_average_results_as_table(data, dataset, 'Mean Acc', dataset_plot_dir)
        save_average_results_as_table(data, dataset, 'Mean IoU', dataset_plot_dir)

        # # Plot each predefined class
        # for cls in dataset_classes:
        #     plot_metric_for_dataset(data, dataset, cls, dataset_plot_dir)

if __name__ == '__main__':
    main()
