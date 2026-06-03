# ---
# jupyter:
#   jupytext:
#     formats: ipynb,py:percent
#     text_representation:
#       extension: .py
#       format_name: percent
#       format_version: '1.3'
#       jupytext_version: 1.19.1
#   kernelspec:
#     display_name: all_sky
#     language: python
#     name: python3
# ---

# %% [markdown]
# # This notebook serves to analyse meteo data from dataset
# ## Notebook clears and recreates required values for training.
#
#
#
# ### Author: Tomas Lajda - xlajdat00.

# %%
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

# %%
df = pd.read_csv("../data/meteo_data/PVAMM.csv", index_col='time', parse_dates=True)
df = df[:"2022-07-31 23:59:00"]
df

# %%
latitude = df["latitude"][df.index[0]]
longitude = df["longitude"][df.index[0]]
df = df.drop(columns=["station_name", "crs", "latitude", "longitude", "elevation"])
df

# %%
df.isnull().sum()

# %%
correlation = df.corr()
correlation

# %%
plt.figure(figsize=(12, 8))
plt.title("Correlation Heatmap")
sns.heatmap(correlation, annot=True, cmap='coolwarm')

# %%
df = df[["GHI", "RH", "T", "SZA"]]
correlation = df.corr()
plt.figure(figsize=(8, 6))
plt.title("Correlation Heatmap (Selected Features)")
sns.heatmap(correlation, annot=True, cmap='coolwarm')

# %%
df.isnull().sum()

# %%
df.loc['2022-04-25':'2022-04-26']["GHI"].plot(figsize=(20, 6))

# %%
df.loc['2022-04-25':'2022-04-30']["T"].plot(figsize=(20, 6))

# %%
# Interpolate missing values
df_imputed = df.interpolate(method='time')

plt.figure(figsize=(20, 6))
plt.title("GHI: Original vs Imputed Data")
plt.plot(df_imputed.loc['2022-04-25':'2022-04-30']["GHI"], label="Imputed", color='red', alpha=0.5)
plt.plot(df.loc['2022-04-25':'2022-04-30']["GHI"], label="Original", color='blue', alpha=0.7)
plt.legend()

# %%
df = df_imputed
df.isnull().sum()


# %% [markdown]
# Clear sky index calculation - measured irradiance against a perfect baseline

# %%
def get_clear_sky_index(ghi, sza):
  sza = np.radians(sza)

  # Haurwitz Model: 1098 * cos(z) * exp(-0.057 / cos(z))
  cos_z = np.cos(sza)
  
  # Avoid division by zero - zenith is 90 degrees
  if cos_z <= 0:
    return 0.0

  clear_sky = 1098 * cos_z * np.exp(-0.057 / cos_z)
  
  if clear_sky < 1.0:
      return 0.0

  clear_sky_index = ghi / clear_sky

  return clear_sky_index


# %%
df["CSI"] = df.apply(lambda row: get_clear_sky_index(row["GHI"],row["SZA"]), axis=1)

# %%
df["2022-04-01 08:00:00":"2022-04-01 09:00:00"]

# %%
df_filtered = df[df["SZA"] < 80]

# %%
correlation = df.corr()
plt.figure(figsize=(8, 6))
plt.title("Correlation Heatmap")
sns.heatmap(correlation, annot=True, cmap='coolwarm')

# %%
filtered_correlation = df_filtered.corr()
plt.figure(figsize=(8, 6))
plt.title("Correlation Heatmap")
sns.heatmap(filtered_correlation, annot=True, cmap='coolwarm')

# %% [markdown]
# Data recreation every 30s

# %%
df = df_filtered
df = df.resample('30s').asfreq()
df = df.interpolate(method='time')

# %%
df.to_csv("../data/meteo_data/PVAMM_processed.csv")
