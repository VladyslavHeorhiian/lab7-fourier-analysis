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