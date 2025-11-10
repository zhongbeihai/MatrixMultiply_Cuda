import matplotlib.pyplot as plt
import numpy as np

N = np.array([256, 512, 1024, 1025, 2047, 2048])

full_score = np.array([400, 1300, 2700, 2000, 2800, 3000])
two_d = np.array([1130.421593, 2082.685732, 2373.68873, 2003.329411, 2289.069493, 2265.278219])
smem  = np.array([801.010178, 1009.504086, 1033.279331, 936.581891, 937.016512, 949.835942])
naive = np.array([274.395571, 319.223109, 331.131205, 436.324234, 172.386669, 201.951008])
ping  = np.array([462.192080, 2060.201110, 3189.518150, 2514.575731, 3602.035126, 3701.601412])
cublas = np.array([2151.949363, 4935.992577, 6748.482247, 5509.980672, 7159.127244, 7604.381059])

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
