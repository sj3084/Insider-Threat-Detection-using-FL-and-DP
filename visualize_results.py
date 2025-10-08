import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from math import pi
import os
import sys

# Check for 'tabulate' dependency required for to_markdown()
try:
    import tabulate
except ImportError:
    print("FATAL ERROR: Missing optional dependency 'tabulate'.")
    print("Please install it using: pip install tabulate")
    sys.exit(1)


# --- 0. Configuration and Aesthetics ---
# Professional, subtle, and calm color palette: Muted Cool/Earthy Tones
CUSTOM_COLORS = ['#AEC6CF', '#A0C9A5', '#E0BBE4', '#577C8A'] 

# Metrics the visualization expects (must match the final evaluation script's output)
FINAL_METRICS = ['Loss', 'Accuracy', 'Recall', 'Precision', 'F1-Score', 'AUC']


# --- 1. Static Benchmark Data (Scenario 1 Only) ---
# This is the Imbalance Baseline data
STATIC_BENCHMARK_DATA = {
    "Scenario": ["1. No Balance (Baseline)"],
    "Loss": [0.0175],
    "Accuracy": [0.9800],
    "Recall": [0.5000],
    "Precision": [1.0000],
    "F1-Score": [0.6667],
    "AUC": [1.0000],
}


def load_single_scenario_eval(filepath, scenario_name, scenario_number):
    """
    Loads a single comprehensive evaluation result from a two-column CSV (Metric, Value).
    If the file is missing, it returns NaN placeholders.
    """
    if not os.path.exists(filepath):
        print(f"Warning: Final evaluation file '{filepath}' for {scenario_name} not found.")
        # Return a row with NaN placeholders
        placeholder = {'Scenario': scenario_name}
        for metric in FINAL_METRICS:
            placeholder[metric] = np.nan
        return pd.DataFrame([placeholder])
    
    try:
        # Assuming the CSV has two columns: Metric, Value
        df = pd.read_csv(filepath)
        
        # Standardize metric names to match FINAL_METRICS
        df['Metric'] = df['Metric'].str.title().replace('F1-score', 'F1-Score') 
        
        df.set_index('Metric', inplace=True)
        data = df['Value'].to_dict()
        
        # Structure the data for merging
        scenario_data = {'Scenario': f'{scenario_number}. {scenario_name}'}
        for metric in FINAL_METRICS:
            # Safely get value, or default to NaN if missing
            scenario_data[metric] = data.get(metric, np.nan) 
            
        print(f"✅ Successfully loaded dynamic data for: {scenario_data['Scenario']}")
        return pd.DataFrame([scenario_data])
        
    except Exception as e:
        print(f"❌ Error loading final evaluation from {filepath}: {e}")
        # Use placeholders if loading fails
        placeholder = {'Scenario': f'{scenario_number}. {scenario_name}'}
        for metric in FINAL_METRICS:
            placeholder[metric] = np.nan
        return pd.DataFrame([placeholder])


def load_final_eval_data():
    """Combines static benchmark with dynamically loaded FL results (Scenarios 2 & 3)."""
    
    # --- Step 1: Load Static Benchmark (Scenario 1) ---
    df_static = pd.DataFrame(STATIC_BENCHMARK_DATA)

    # --- Step 2: Load Dynamic Final Results (Renumbered for Output) ---
    
    # Non-DP Weights (now Scenario 2)
    df_non_dp = load_single_scenario_eval(
        'final_non_dp_eval.csv', 'Weights (Non-DP)', 2
    )
    
    # DP + Weights (now Scenario 3)
    df_dp = load_single_scenario_eval(
        'final_dp_eval.csv', 'DP + Weights (Final)', 3
    )
    
    # --- Step 3: Combine All Results ---
    eval_df = pd.concat([df_static, df_non_dp, df_dp], ignore_index=True)
    return eval_df

# Load the data automatically at the start of the script
eval_df = load_final_eval_data()


# --- 2. Load Simulation History (Round-by-Round) ---
def load_history_data(filepath, name):
    """Safely loads history data for plotting."""
    try:
        if os.path.exists(filepath):
            df = pd.read_csv(filepath)
            # Ensure column names are lowercased for plotting consistency
            df.columns = [col.lower().replace('-', '').replace('score', '') for col in df.columns] 
            print(f"✅ Loaded history data from: {filepath}")
            return df
        else:
            print(f"Warning: History file '{filepath}' ({name}) not found. Skipping plot line.")
            return None
    except Exception as e:
        print(f"❌ Error loading history file '{filepath}': {e}")
        return None

# These files contain history for Scenarios 2 and 3 
history_base = load_history_data("simulation_metrics.csv", "Non-DP")
history_dp = load_history_data("simulation_metrics_dp.csv", "DP")


# --- 3. Plotting Functions ---
def plot_history(history_base, history_dp, metric):
    """Plots a metric (loss or f1) over FL rounds for non-DP vs DP."""
    
    # Normalize metric name to match column names ('loss' or 'f1')
    metric_lower = metric.lower().replace('-', '').replace('score', '') 
    
    plt.figure(figsize=(10, 6))
    
    if history_base is None and history_dp is None:
        print(f"Skipping history plot for {metric}: No history data found.")
        return

    # Non-DP Plot (Scenario 2)
    if history_base is not None and metric_lower in history_base.columns:
        plt.plot(history_base['round'], history_base[metric_lower], 
                 label='2. Weights (Non-DP)', 
                 color=CUSTOM_COLORS[2], 
                 marker='o', markersize=4, linestyle='--')
    
    # DP Plot (Scenario 3)
    if history_dp is not None and metric_lower in history_dp.columns:
        plt.plot(history_dp['round'], history_dp[metric_lower], 
                 label='3. DP + Weights (Final)', 
                 color=CUSTOM_COLORS[3], 
                 marker='x', markersize=4, linestyle='-')
        
    plt.title(f'Aggregated Evaluation {metric} vs. Federated Learning Round', fontsize=14, fontweight='bold')
    plt.xlabel('Federated Learning Round', fontsize=12)
    plt.ylabel(metric, fontsize=12)
    plt.legend(loc='best', fontsize=10)
    plt.grid(True, linestyle=':', alpha=0.6)
    plt.tight_layout()
    plt.savefig(f'{metric_lower}_history.png')
    plt.close()
    print(f"✅ Saved plot: {metric_lower}_history.png")


def plot_final_comparison(df, metrics_to_plot):
    """Plots a final bar chart comparison for all scenarios."""
    
    # Filter for the three required scenarios (1, 2, 3)
    scenarios_to_keep = ['1. No Balance (Baseline)', '2. Weights (Non-DP)', '3. DP + Weights (Final)']
    df_clean = df[df['Scenario'].isin(scenarios_to_keep)].dropna(subset=metrics_to_plot, how='all')

    if df_clean.empty:
        print("❌ Cannot generate final bar chart: Evaluation data is missing for required scenarios.")
        return
    
    X = np.arange(len(df_clean['Scenario']))
    bar_width = 0.15
    
    fig, ax = plt.subplots(figsize=(18, 7)) 
    
    bar_colors = ['#87C8F2', '#EBA48B', '#B7E0A7', '#69A3B5', '#D2B4DE']
    
    for i, metric in enumerate(metrics_to_plot):
        ax.bar(X + i * bar_width, df_clean[metric], bar_width, label=metric, color=bar_colors[i % len(bar_colors)])

    ax.set_title('Final Global Evaluation: Comparison of Core Scenarios (Baseline, Utility, Privacy)', fontsize=16, fontweight='bold')
    ax.set_ylabel('Score (Higher is Better)', fontsize=14)
    ax.set_yticks(np.arange(0, 1.1, 0.1)) 
    ax.set_ylim(0, 1.05) 

    ax.set_xticks(X + (len(metrics_to_plot) - 1) * bar_width / 2)
    
    ax.set_xticklabels(df_clean['Scenario'], rotation=0, ha="center", fontsize=12) 
    
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, -0.25), ncol=len(metrics_to_plot), fontsize=10)
    ax.grid(axis='y', linestyle='--', alpha=0.7)
    
    plt.tight_layout(rect=[0, 0.15, 1, 1]) 
    
    plt.savefig('final_evaluation_comparison_barchart.png')
    plt.close()
    print("✅ Saved plot: final_evaluation_comparison_barchart.png")


def plot_radar_chart(df, metrics_to_plot):
    """Plots a radar chart comparing all scenarios across key classification metrics."""
    
    # Filter for the three required scenarios (1, 2, 3)
    scenarios_to_keep = ['1. No Balance (Baseline)', '2. Weights (Non-DP)', '3. DP + Weights (Final)']
    df_clean = df[df['Scenario'].isin(scenarios_to_keep)].dropna(subset=metrics_to_plot, how='all')
    
    if df_clean.empty:
        print("❌ Cannot generate radar chart: Evaluation data is missing for required scenarios.")
        return

    categories = metrics_to_plot
    categories = categories + [categories[0]] # Close the circle

    num_vars = len(metrics_to_plot)
    angles = np.linspace(0, 2 * pi, num_vars, endpoint=False).tolist()
    angles += angles[:1]
    
    fig, ax = plt.subplots(figsize=(8, 8), subplot_kw=dict(polar=True))
    
    scenarios = df_clean['Scenario']
    
    for i, scenario in enumerate(scenarios):
        # Extract values and close the loop
        values = df_clean.loc[df_clean['Scenario'] == scenario, metrics_to_plot].values[0].tolist()
        values += values[:1]
        
        # Color mapping based on position in the filtered list (0, 1, 2)
        color = CUSTOM_COLORS[i % len(CUSTOM_COLORS)]
        
        ax.plot(angles, values, color=color, linewidth=2, linestyle='solid', label=scenario)
        ax.fill(angles, values, color=color, alpha=0.1)

    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(categories[:-1], fontsize=12)
    
    # Set radial ticks (y-axis)
    ax.set_yticks(np.arange(0, 1.1, 0.2))
    ax.set_yticklabels([f'{x:.1f}' for x in np.arange(0, 1.1, 0.2)], color="grey", size=8)
    ax.set_ylim(0, 1.0)
    
    ax.set_title('Performance Profile (Radar Chart)', size=16, y=1.1, fontweight='bold')
    ax.legend(loc='lower center', bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=10)
    
    plt.tight_layout()
    plt.savefig('final_evaluation_comparison_radar.png')
    plt.close()
    print("✅ Saved plot: final_evaluation_comparison_radar.png")


def create_history_table(history_base, history_dp):
    """Generates a Markdown table comparing Loss and F1 over all FL rounds."""
    
    history_dfs = {}
    
    # Prepare Non-DP data (Scenario 2)
    if history_base is not None and 'loss' in history_base.columns and 'f1' in history_base.columns:
        history_dfs['base'] = history_base[['round', 'loss', 'f1']].round(4)
        history_dfs['base'].columns = ['Round', 'Loss (2. Non-DP Weights)', 'F1 (2. Non-DP Weights)']

    # Prepare DP data (Scenario 3)
    if history_dp is not None and 'loss' in history_dp.columns and 'f1' in history_dp.columns:
        history_dfs['dp'] = history_dp[['round', 'loss', 'f1']].round(4)
        history_dfs['dp'].columns = ['Round', 'Loss (3. DP + Weights)', 'F1 (3. DP + Weights)']

    # Merge or use single dataframe
    if 'base' in history_dfs and 'dp' in history_dfs:
        table_df = history_dfs['base'].merge(history_dfs['dp'], on='Round', how='outer').fillna('N/A')
        title = "Full Convergence History: Non-DP Weights vs. DP + Weights"
    elif 'base' in history_dfs:
        table_df = history_dfs['base']
        title = "Convergence History: Non-DP Weights Only (DP data missing)"
    elif 'dp' in history_dfs:
        table_df = history_dfs['dp']
        title = "Convergence History: DP + Weights Only (Non-DP data missing)"
    else:
        print("Warning: No simulation history files found for table generation.")
        return "No History Data Available", None
    
    markdown_table = table_df.to_markdown(index=False)
    return title, markdown_table


def create_final_results_table(df):
    """Generates a Markdown table comparing all final evaluation metrics across all three scenarios."""
    
    title = "Comprehensive Final Evaluation Metrics (Scenarios 1-3)"
    
    # Filter to show only the three required scenarios
    scenarios_to_keep = ['1. No Balance (Baseline)', '2. Weights (Non-DP)', '3. DP + Weights (Final)']
    df_filtered = df[df['Scenario'].isin(scenarios_to_keep)]
    
    # Round all numerical columns to 4 decimal places for presentation
    df_rounded = df_filtered.copy()
    for col in df_rounded.columns:
        if col != 'Scenario':
            # Handle NaN values before rounding
            df_rounded[col] = df_rounded[col].apply(lambda x: f'{x:.4f}' if pd.notna(x) else 'N/A')
    
    markdown_table = df_rounded.to_markdown(index=False)
    return title, markdown_table


# --- 4. Execution ---

if __name__ == "__main__":
    
    # Note: eval_df is loaded globally at the top of the script.
    
    print("Generating simulation history plots...")
    plot_history(history_base, history_dp, 'Loss') 
    plot_history(history_base, history_dp, 'F1-Score') 
    
    print("Generating final comparison charts...")
    # Only use classification metrics (excluding Loss) for the visual comparisons
    classification_metrics = ['Recall', 'F1-Score', 'Precision', 'Accuracy', 'AUC']
    
    # 1. Bar Chart (Detailed Comparison)
    plot_final_comparison(eval_df, classification_metrics) 
    
    # 2. Radar Chart (Profile Comparison)
    plot_radar_chart(eval_df, classification_metrics) 
    
    # 3. History Table (Round-by-Round Data)
    print("Generating round-by-round results table...")
    history_table_title, history_table_content = create_history_table(history_base, history_dp)
    
    # 4. Final Results Table (All Scenarios)
    print("Generating comprehensive final evaluation table...")
    final_table_title, final_table_content = create_final_results_table(eval_df)
    
    # Combine both tables into a single Markdown file
    if history_table_content or final_table_content:
        output_filename = 'evaluation_results_summary.md'
        try:
            with open(output_filename, 'w') as f:
                f.write(f"## {final_table_title}\n\n")
                f.write(final_table_content)
                f.write("\n\n---\n\n")
                f.write(f"## {history_table_title}\n\n")
                f.write(history_table_content if history_table_content else "No history data available.")
                
            print(f"✅ Successfully wrote all table content to: {output_filename}")
        except IOError as e:
            print(f"❌ Error writing table file '{output_filename}': {e}")
        
    print("\nVisualization complete. Check your directory for 4 new .png files and 1 .md file.")
