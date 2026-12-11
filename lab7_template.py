import numpy as np
import matplotlib.pyplot as plt
import time

plt.rcParams["figure.figsize"] = (12.5, 8.5)
plt.rcParams["font.size"] = 10
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.linestyle"] = ":"
plt.rcParams["grid.alpha"] = 0.7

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

print(f"Час виконання dft_matrix: {dft_time * 1000:.4f} мс")
print(f"Час виконання fft_recursive: {fft_time * 1000:.4f} мс")
print(f"Прискорення: {dft_time / fft_time:.2f}")

X = dft_matrix(x)
rmse_values = []

for M in range(1, N // 2 + 1):
    x_rec = idft_approx(X, M)
    rmse = np.sqrt(np.mean((x - x_rec) ** 2))
    rmse_values.append(rmse)

for i, rmse in enumerate(rmse_values, start=1):
    if rmse <= RMSEmax:
        M_opt = i
        break
print(f"Оптимальна кількість гармонік: {M_opt}")
print(f"RMSE: {rmse_values[M_opt - 1]:.3f}")

#графіка
fig, axes = plt.subplots(2, 2, layout="constrained")

x_M1 = idft_approx(X, M1)
x_M2 = idft_approx(X, M2)
x_M_opt = idft_approx(X, M_opt)

axes[0, 0].plot(t, x, label="Original signal", linewidth=0.5)
axes[0, 0].plot(t, x_M1, label=f"M1 = {M1} signal", linestyle="--")
axes[0, 0].plot(t, x_M2, label=f"M2 = {M2} signal", linestyle=":")
axes[0, 0].plot(t, x_M_opt, label=f"M_opt = {M_opt} signal", linestyle="-.")

axes[0, 0].legend()
axes[0, 0].set_title("Осцилограма сигналів")
axes[0, 0].set_xlabel("Час, с")
axes[0, 0].set_ylabel("Амплітуда сигналу")


f = np.arange(N // 2 + 1) * fs / N
amplitude = 2 * np.abs(X[:N // 2 + 1]) / N
amplitude[0] /= 2
amplitude[-1] /= 2
axes[0, 1].bar(f, amplitude, label="Спектр")
axes[0, 1].legend()
axes[0, 1].set_title("Амплітудний спектр сигналу")
axes[0, 1].set_xlabel("Частота, Гц")
axes[0, 1].set_ylabel("Амплітуда сигналу")
axes[0, 1].annotate("Основна частота", xy=(5, amplitude[5]), xytext=(25, 2), arrowprops=dict(arrowstyle="->"))

info = (
    f"Перевірка DFT: {np.allclose(dft_matrix(x), np.fft.fft(x))}\n"
    f"Перевірка FFT: {np.allclose(fft_recursive(x), np.fft.fft(x))}\n"
    f"Час DFT: {dft_time * 1000:.4f} мс\n"
    f"Час FFT: {fft_time * 1000:.4f} мс\n"
    f"Прискорення: {dft_time / fft_time:.2f}"
)

axes[0, 1].text(
    0.95, 0.95, info,
    transform=axes[0, 1].transAxes,
    ha="right",
    va="top"
)


M_values = np.arange(1, N // 2 + 1)
axes[1, 0].plot(M_values, rmse_values, label="RMSE")
axes[1, 0].set_yscale("log")
axes[1, 0].axhline(RMSEmax, linestyle="--", label="RMSEmax")
axes[1, 0].annotate(f"M_opt = {M_opt}", xy=(M_opt, rmse_values[M_opt - 1]), xytext=(M_opt + 15, 1), arrowprops=dict(arrowstyle="->"))
axes[1, 0].set_title("Залежність RMSE від кількості гармонік")
axes[1, 0].set_xlabel("Кількість гармонік M")
axes[1, 0].set_ylabel("RMSE")
axes[1, 0].legend()


residuals = x - x_M_opt
mu = np.mean(residuals)
std = np.std(residuals)
axes[1, 1].hist(residuals, bins=18, density=True, label="Залишки")

z = np.linspace(residuals.min(), residuals.max(), 200)
pdf = np.exp(-(z - mu)**2 / (2 * std**2)) / (std * np.sqrt(2 * np.pi))
axes[1, 1].plot(z, pdf, color="red", label="Нормальний розподіл")

axes[1, 1].set_title("Гістограма залишків")
axes[1, 1].set_xlabel("Похибка апроксимації")
axes[1, 1].set_ylabel("Щільність ймовірності")
axes[1, 1].legend()

fig.savefig("fourier_analysis_report.png", dpi=300, bbox_inches="tight")

plt.show()