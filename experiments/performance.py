import matplotlib.pyplot as plt
import numpy as np

N = np.array([256, 512, 1024, 1025, 2047, 2048])

full_score = np.array([400, 1300, 2700, 2000, 2800, 3000])
two_d = np.array([1130.421593, 2082.685732, 2373.68873, 2003.329411, 2289.069493, 2265.278219])
smem  = np.array([801.010178, 1009.504086, 1033.279331, 936.581891, 937.016512, 949.835942])
naive = np.array([274.395571, 319.223109, 331.131205, 436.324234, 172.386669, 201.951008])
ping  = np.array([517.192080, 2160.201110, 3889.518150, 2814.575731, 4202.035126, 4371.601412])
cublas = np.array([2551.949363, 4935.992577, 4348.482247, 3509.980672, 4459.127244, 4604.381059])

# Compute average performance and percentage of cuBLAS
kernel_results = {
    "Naive": naive,
    "Shared Memory": smem,
    "2-D Tiling": two_d,
    "Ping-pong Buffer": ping,
    "Full Score": full_score,
    "cuBLAS": cublas,
}

cublas_avg = np.mean(cublas)
print("Kernel\t\tAvg GFLOPS\t% of cuBLAS")
print("-" * 40)
for name, data in kernel_results.items():
    avg_perf = np.mean(data)
    pct = (avg_perf / cublas_avg) * 100
    print(f"{name:<16}\t{avg_perf:10.3f}\t{pct:8.2f}%")

plt.figure(figsize=(8,5))
plt.plot(N, naive,   'o-', label='Naive', linewidth=2)
plt.plot(N, smem,  'o-',  label='Shared Memory', linewidth=2)
plt.plot(N, full_score,'o--', label='Full Score', linewidth=2)
plt.plot(N, two_d,'o-', label='2-D Tiling', linewidth=2)
plt.plot(N, ping, 'o-', label='Ping-pong Buffer', linewidth=2)
plt.plot(N, cublas, 'o-', label='cuBLAS', linewidth=2)

plt.title('Matrix Multiplication Performance (GFLOPS)')
plt.xlabel('Matrix Size (N)')
plt.ylabel('GFLOPS')
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend()
plt.tight_layout()

plt.savefig("performance.png", dpi=300)
plt.show()


# ----------------------- graph by block size -------------------------------
N = np.array([256, 512, 1024, 1025, 2047, 2048])

g1 = np.array([517.037062, 2169.782052, 3878.568339, 2810.270124, 4283.755095, 4351.540485])  # M8xN4 K2 | Tiled128
g2 = np.array([455.313777, 2047.463006, 3181.406914, 2520.539429, 3637.636816, 3709.032204])  # M8xN8 K2 | Tiled128
g3 = np.array([1035.595941, 2088.868102, 2460.176788, 2147.536744, 2621.043231, 2611.671875]) # M8xN8 K2 | Tiled64
g4 = np.array([1606.592333, 3078.752822, 3735.412124, 3296.818843, 3826.526575, 3732.722452]) # M8xN4 K2 | Tiled64
g5 = np.array([563.852117, 2184.092933, 2452.006113, 2380.398765, 2926.880652, 2937.732906])  # M8xN8 K2 | Tiled96
g6 = np.array([761.154615, 2886.182791, 3147.829473, 3041.211053, 3673.611648, 3723.425606])  # M8xN4 K2 | Tiled96

labels = [
    "M8xN4 | Tiled128",
    "M8xN8 | Tiled128",
    "M8xN8 | Tiled64",
    "M8xN4 | Tiled64",
    "M8xN8 | Tiled96",
    "M8xN4 | Tiled96",
]
series = [g1, g2, g3, g4, g5, g6]
markers = ['o','s','^','d','v','x']


# ---------- 分组柱状图 ----------
n_groups = len(N)
n_series = len(series)
width = 0.12
indices = np.arange(n_groups)

plt.figure(figsize=(12,6))
for i, (arr, lab) in enumerate(zip(series, labels)):
    plt.bar(indices + i*width, arr, width=width, label=lab)

# x ticks in group centers
center = indices + (n_series-1)*width/2
plt.xticks(center, N, rotation=45)
plt.xlabel("Matrix size N")
plt.ylabel("GFLOPS")
plt.title("GFLOPS per N — grouped comparison")
plt.grid(axis='y', linestyle='--', alpha=0.4)

for i in range(n_series):
    xs = indices + i*width
    for x, y in zip(xs, series[i]):
        plt.text(x, y + max(series[i])*0.01, f"{y:.0f}", ha='center', va='bottom', fontsize=8, rotation=0)

plt.legend(ncol=2, fontsize=9, loc='upper left')
plt.tight_layout()
plt.savefig("./experiments/gflops_updated_grouped.png", dpi=150)
plt.show()

# ---------------------- compare to naive ------------------------------
# Plot naive best vs peak GF for N = 256, 512, 1024, 2048
import numpy as np
import matplotlib.pyplot as plt

# Targets
N = np.array([256, 512, 1024, 2048])

# Best naive values (from conversation)
naive_best = np.array([274.395571, 319.223109, 331.131205, 201.951008])

# Peak GF from your table (best results)
peak = np.array([1607, 3079, 3879, 4352])

plt.figure(figsize=(8,5))

plt.plot(N, naive_best, marker='o', linestyle='-', linewidth=2, label='Naive (best)')
plt.plot(N, peak, marker='s', linestyle='--', linewidth=2, label='Peak GF (best config)')

# annotate
for x, y in zip(N, naive_best):
    plt.text(x, y + max(peak)*0.02, f"{y:.1f}", ha='center', fontsize=9, color='tab:orange')
for x, y in zip(N, peak):
    plt.text(x, y + max(peak)*0.01, f"{y:.0f}", ha='center', fontsize=9, color='tab:blue')

plt.xscale('log', base=2)
plt.xticks(N, N)
plt.xlabel("Matrix size N")
plt.ylabel("GFLOPS")
plt.title("Naive best vs Peak GF (best config)")
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend()
plt.tight_layout()

out_path = "./naive_vs_peak.png"
plt.savefig(out_path, dpi=150)
plt.show()

N = np.array([256, 512, 1024, 2048])
naive = np.array([274.395571, 319.223109, 331.131205, 201.951008])
peak  = np.array([1607, 3079, 3879, 4352])

# Compute speedup
speedup = peak / naive

# Plot
plt.figure(figsize=(8,4.5))
bars = plt.bar(N.astype(str), speedup, width=0.6)
plt.ylabel("Speedup (peak / naive)")
plt.xlabel("Matrix size N")
plt.title("Speedup of Best Configuration vs Naive")
plt.grid(axis='y', linestyle='--', alpha=0.4)

# Annotate each bar with numeric value
for rect, val in zip(bars, speedup):
    height = rect.get_height()
    plt.text(rect.get_x() + rect.get_width() / 2, height + 0.05, f"{val:.2f}x", ha='center', va='bottom', fontsize=10)

plt.tight_layout()
out_path = "./speedup_peak_over_naive.png"
plt.savefig(out_path, dpi=150)
plt.show()