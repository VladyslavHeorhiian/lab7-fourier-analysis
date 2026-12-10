import numpy as np
import matplotlib.pyplot as plt
import time

N = 256
sigma = 0.25
T = 1.0
fs = N / T
M1 = 5
M2 = 10
RMSEmax = 0.28

t = np.linspace(0, T, N, endpoint = False)
x0 = 2.5 * np.sin(2 * np.pi * 5 * t) + 0.8 * np.sin(2 * np.pi * 15 * t + np.pi / 4)

rng = np.random.default_rng(seed=1)
noise = rng.normal(0, sigma, N)

x = x0 + noise

np.savez("signal_data.npz", t=t, x=x)
with np.load("signal_data.npz") as data:
    t_loaded = data["t"]
    x_loaded = data["x"]

if np.array_equal(t, t_loaded) and np.array_equal(x, x_loaded):
    print("Початкові та збережені масиви однакові")
else:
    print("шось не так(")

def dft_matrix(x: np.ndarray) -> np.ndarray:
    N = x.size
    n = np.arange(N)
    k = n.reshape((N, 1))
    W = np.exp(-2j * np.pi * k * n / N)
    return W @ x

def idft_approx(X, M):
    N = X.size

    X_trunc = np.zeros_like(X, dtype=np.complex128)

    X_trunc[0] = X[0]
    X_trunc[1:M+1] = X[1:M+1]
    X_trunc[-M:] = X[-M:]

    n = np.arange(N)
    k = n.reshape((N, 1))

    W = np.exp(2j * np.pi * k * n / N)

    return np.real(W @ X_trunc / N)

def fft_recursive(x):
    N = x.size

    if N <= 1:
        return x.astype(np.complex128)

    even = fft_recursive(x[::2])
    odd = fft_recursive(x[1::2])

    factor = np.exp(-2j * np.pi * np.arange(N // 2) / N) * odd

    return np.concatenate([even + factor, even - factor])

if np.allclose(dft_matrix(x), np.fft.fft(x)):
    print("dft_matrix працює точно")
else:
    print("шось не так( підстава")

if np.allclose(fft_recursive(x), np.fft.fft(x)):
    print("fft_recursive працює точно")
else:
    print("шось не так( переробляй!")

x_test = rng.normal(0, sigma, 1024)

start_time = time.perf_counter()
dft_matrix(x_test)
dft_time = time.perf_counter() - start_time

start_time = time.perf_counter()
fft_recursive(x_test)
fft_time = time.perf_counter() - start_time

print(f"Час виконання dft_matrix: {dft_time * 1000:.2f} мс")
print(f"Час виконання fft_recursive: {fft_time * 1000:.2f} мс")
print(f"Прискорення: {dft_time / fft_time:.2f}")

X = dft_matrix(x)
rmse_values = []

for M in range(1, N // 2 + 1):
    x_rec = idft_approx(X, M)
    rmse = np.sqrt(np.mean((x - x_rec) ** 2))
    rmse_values.append(rmse)

for i, rmse in enumerate(rmse_values, start=1):
    if rmse <= RMSEmax:
        Mopt = i
        break
print(f"Оптимальна кількість гармонік: {Mopt}")
print(f"RMSE: {rmse_values[Mopt - 1]:.3f}")