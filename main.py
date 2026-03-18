import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from statsmodels.tsa.seasonal import seasonal_decompose


if __name__ == "__main__":
    # Legge solo la colonna set2 dal file CSV
    original_traffic = pd.read_csv("traffico16.csv", usecols=["set2"])

    first_part = original_traffic.iloc[0:13]
    second_part = original_traffic.iloc[16:]

    print(original_traffic.shape)
    print(first_part.shape)
    print(second_part.shape)

    plt.figure()
    plt.plot(original_traffic, label="original", color="red")
    plt.plot(first_part, label="missing", color="blue")
    plt.plot(second_part, label="missing", color="blue")
    plt.legend()

    # Unisce le due parti e ricrea l'indice completo: le righe mancanti diventano NaN
    reconstructed_df = pd.concat([first_part, second_part], axis=0)
    full_index = range(len(original_traffic))
    reconstructed_df = reconstructed_df.reindex(full_index)

    series = reconstructed_df["set2"]

    forward_filled = series.ffill()
    backward_filled = series.bfill()
    mean_filled = series.fillna(series.mean())
    interpolated = series.interpolate()

    plt.figure()
    plt.plot(original_traffic["set2"], label="original", color="red", linestyle="--")
    plt.plot(interpolated, label="interpolated", color="blue")
    plt.plot(forward_filled, label="ffill", color="green")
    plt.plot(backward_filled, label="bfill", color="orange")
    plt.legend()

    filled_df = original_traffic.fillna(value=original_traffic.mean())

    result = seasonal_decompose(filled_df, model="additive", period=7)

    observed = result.observed
    trend = result.trend
    seasonal = result.seasonal
    resid = result.resid

    resid_std = resid.std()

    plt.figure()
    plt.plot(resid, "o", label="datapoints")
    plt.hlines(0, 0, len(resid))
    plt.hlines(1.5 * resid_std, 0, len(resid), color="red", label="std limits")
    plt.hlines(-1.5 * resid_std, 0, len(resid), color="red")
    plt.legend()

    plt.show()