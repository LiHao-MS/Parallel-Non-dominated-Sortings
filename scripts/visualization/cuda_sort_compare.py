import json
import os
from re import sub
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
from matplotlib import font_manager

# =================配置区域=================
JSON_PATH = "./data/cuda/benchmark_results.json"
OUTPUT_DIR = "./data/cuda/fig"
FONT_CHINESE = "SimSun"  # 宋体
FONT_ENGLISH = "Times New Roman"  # 英文字体

# 算法名称美化映射
ALGO_MAP = {
    "ndsort_bisplit": "HMP-NDSort",
    "ndsort_tilewise": "ITP-NDSort",
}

# 定义算法特定的视觉风格，确保全图统一
# key: 算法名, value: {颜色, 标记, 线型(dashes)}
# dashes: (实线长度, 间隔长度, ...) 空元组为实线
ALGO_PALETTE = {
    "HMP-NDSort": "#1f77b4",
    "ITP-NDSort": "#d62728",
}
ALGO_MARKERS = {"HMP-NDSort": "o", "ITP-NDSort": "s"}  # o=圆, s=方, ^=三角
ALGO_DASHES = {
    "HMP-NDSort": "",
    "ITP-NDSort": (2, 2),
}

def set_style():
    sns.set_style("ticks")
    sns.set_context("paper", font_scale=1.4)

    # 配置跨族字体列表：英文用 Times New Roman，中文用 SimSun
    plt.rcParams["font.family"] = ["Times New Roman", "SimSun"]
    plt.rcParams["axes.unicode_minus"] = False
    plt.rcParams["xtick.direction"] = "in"
    plt.rcParams["ytick.direction"] = "in"
    plt.rcParams["pdf.fonttype"] = 42
    plt.rcParams["ps.fonttype"] = 42


# =================数据处理================


def load_and_process_data(json_path):
    with open(json_path, "r") as f:
        raw_data = json.load(f)

    records = []
    for algo_name, dim_data in raw_data.items():
        pretty_name = ALGO_MAP.get(algo_name, algo_name)
        for d_str, pop_data in dim_data.items():
            d = int(d_str)
            for n_str, metrics in pop_data.items():
                n = int(n_str)
                times = metrics.get("all_times", [])
                ranks = metrics.get("all_max_ranks", [])

                count = len(times)
                for i in range(count):
                    row = {
                        "Algorithm": pretty_name,
                        "Dimension": d,
                        "Population": n,
                        "Time(ms)": times[i],
                        "Max Rank": ranks[i] if i < len(ranks) else np.nan,
                    }
                    records.append(row)
    return pd.DataFrame(records)


def remove_outliers(df, column, by_columns):
    cleaned_df = pd.DataFrame()
    grouped = df.groupby(by_columns)
    for name, group in grouped:
        Q1 = group[column].quantile(0.25)
        Q3 = group[column].quantile(0.75)
        IQR = Q3 - Q1
        mask = (group[column] >= (Q1 - 1.5 * IQR)) & (group[column] <= (Q3 + 1.5 * IQR))
        cleaned_df = pd.concat([cleaned_df, group[mask]])
    return cleaned_df


# =================绘图逻辑=================


def save_plot(filename, subfolder):
    path = os.path.join(OUTPUT_DIR, subfolder)
    os.makedirs(path, exist_ok=True)
    full_path = os.path.join(path, filename)
    # plt.savefig(full_path + ".pdf", bbox_inches="tight", format="pdf")
    plt.savefig(full_path + ".svg", bbox_inches="tight", format="svg")
    print(f"Saved: {full_path}")
    plt.close()


def plot_time_vs_pop(df):
    """3. 时间随种群增加 (严格控制线型和标记)"""
    target_dims = [2, 5, 10, 15, 20]
    target_dims = [d for d in target_dims if d in df["Dimension"].unique()]

    # 过滤数据：根据你的 ALGO_MAP，这里应该包含你想要对比的算法名称
    # 如果想画所有算法，可以直接使用 df
    filtered_df = df[df['Algorithm'].str.contains('HMP-NDSort|ITP-NDSort')]

    for dim in target_dims:
        subset = filtered_df[filtered_df["Dimension"] == dim]
        plt.figure(figsize=(8, 6))

        # 核心修改：同时映射 hue 和 style，并指定 markers 和 dashes 字典
        sns.lineplot(
            data=subset,
            x="Population",
            y="Time(ms)",
            hue="Algorithm",
            style="Algorithm",
            palette=ALGO_PALETTE,
            markers=ALGO_MARKERS,
            dashes=ALGO_DASHES,
            errorbar=("ci", 95),
        )

        plt.xscale("log")
        plt.yscale("log")
        plt.title(f"Runtime vs. Population (Dim={dim})")
        plt.xlabel("Population Size ($N$)")
        plt.ylabel("Time (ms)")
        plt.grid(True, which="both", ls="--", alpha=0.3)
        save_plot(f"time_vs_pop_dim_{dim}", "runtime_analysis")


def plot_time_vs_dim(df):
    """4. 时间随目标增加 (严格控制线型和标记)"""
    target_pops = [1600, 12800, 51200, 102400]
    target_pops = [p for p in target_pops if p in df["Population"].unique()]

    # 过滤数据
    filtered_df = df[df['Algorithm'].str.contains('ITP-NDSort|HMP-NDSort')]

    for pop in target_pops:
        subset = filtered_df[filtered_df["Population"] == pop]
        plt.figure(figsize=(8, 6))

        # 核心修改：使用自定义的 markers 和 dashes
        sns.lineplot(
            data=subset,
            x="Dimension",
            y="Time(ms)",
            hue="Algorithm",
            style="Algorithm",
            palette=ALGO_PALETTE,
            markers=ALGO_MARKERS,
            dashes=ALGO_DASHES,
            errorbar=("ci", 95),
        )

        plt.yscale("log")
        plt.title(f"Runtime vs. Dimension ($N$={pop})")
        plt.xlabel("Dimension ($D$)")
        plt.ylabel("Time (ms)")
        plt.xticks(sorted(subset["Dimension"].unique()))
        plt.grid(True, which="both", ls="--", alpha=0.3)
        save_plot(f"time_vs_dim_pop_{pop}", "runtime_analysis")

def plot_speedup_heatmap(df):
    """额外分析：加速比热力图 (无线性变化，保持原样)"""
    
    # 过滤：只比较种群数在 1024 以上的情况
    df = df[df["Population"] > 1024]
    if df.empty:
        print("Warning: No data found for Population >= 1024, skipping heatmap.")
        return

    # 在函数开始处指定要比较的两个算法
    baseline_algo = "HMP-NDSort"  # 基准算法
    comparison_algo = "ITP-NDSort"  # 用于比较的算法
    
    avg_times = (
        df.groupby(["Algorithm", "Dimension", "Population"])["Time(ms)"]
        .mean()
        .reset_index()
    )

    # 确保基准算法存在于数据中
    if baseline_algo not in avg_times["Algorithm"].unique():
        print(f"Warning: {baseline_algo} not found in data, skipping heatmap.")
        return

    pivot_baseline = avg_times[avg_times["Algorithm"] == baseline_algo].pivot(
        index="Dimension", columns="Population", values="Time(ms)"
    )

    # 获取用于比较的算法数据
    if comparison_algo not in avg_times["Algorithm"].unique():
        print(f"Warning: {comparison_algo} not found in data, skipping heatmap.")
        return
        
    pivot_comparison = avg_times[avg_times["Algorithm"] == comparison_algo].pivot(
        index="Dimension", columns="Population", values="Time(ms)"
    )

    common_idx = pivot_baseline.index.intersection(pivot_comparison.index)
    common_col = pivot_baseline.columns.intersection(pivot_comparison.columns)

    # 计算加速比: comparison_algo Time / baseline_algo Time
    # > 1.0 表示 baseline_algo 更快 (comparison_algo 耗时更长)
    # < 1.0 表示 comparison_algo 更快 (comparison_algo 耗时更短)
    speedup = (
        pivot_comparison.loc[common_idx, common_col]
        / pivot_baseline.loc[common_idx, common_col]
    )

    plt.figure(figsize=(12, 8))
    sns.heatmap(
        speedup,
        annot=True,
        fmt=".1f",
        cmap="vlag",
        center=1.0,
        cbar_kws={"label": f"{comparison_algo} / {baseline_algo}"},
    )

    # plt.title(
    #     f"{baseline_algo} 相对于 {comparison_algo} 的运行时间"
    # )
    plt.xlabel("种群规模", fontdict={"family": FONT_CHINESE})
    plt.ylabel("目标数", fontdict={"family": FONT_CHINESE})
    plt.gca().invert_yaxis()
    save_plot(f"speedup_heatmap_{comparison_algo}_vs_{baseline_algo}", "extra_insights")


def main():
    print("Step 1: Loading Data...")
    df = load_and_process_data(JSON_PATH)

    print("Step 2: Cleaning Outliers...")
    df_clean = remove_outliers(df, "Time(ms)", ["Algorithm", "Dimension", "Population"])

    set_style()
    print("Step 3: Generating Plots with Line Styles & Markers...")

    plot_time_vs_pop(df_clean)
    plot_time_vs_dim(df_clean)
    plot_speedup_heatmap(df_clean)

    print(f"\nAnalysis Complete! Figures saved to: {os.path.abspath(OUTPUT_DIR)}")


if __name__ == "__main__":
    main()
