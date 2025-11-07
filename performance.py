import matplotlib.pyplot as plt
import numpy as np

N = np.array([256, 512, 1024, 1025, 2047, 2048])

full_score = np.array([400, 1300, 2700, 2000, 2800, 3000])
naive = np.array([35.750118, 85.984627, 109.112837, 131.067626, 134.786549, 130.521717])
shared = np.array([584.700824, 722.982025, 868.230732, 812.565286, 907.355259, 947.499143])
twoDTiling = np.array([634.238343, 1039.996219, 1263.441284, 1142.410789, 1138.933003, 1165.780530])

plt.figure(figsize=(8,5))
plt.plot(N, naive, 'o--', label='Naive', linewidth=2)
plt.plot(N, shared, 'o-', label='Shared Memory', linewidth=2)
plt.plot(N, full_score, 's-', label='Full Score', linewidth=2)
plt.plot(N, twoDTiling, 'o-', label='2-D Tiling', linewidth=2)

plt.title('Matrix Multiplication Performance (GFLOPS)')
plt.xlabel('Matrix Size (N)')
plt.ylabel('GFLOPS')
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend()
plt.tight_layout()

plt.show()