import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
from pathlib import Path
import scipy as scp
from scipy import signal



currentDirectory = Path.cwd()
filepath = Path.cwd() / 'moku_stage_run\photodiode_stage_20261204_172719.csv'



photodiodeDF = pd.read_csv(filepath, 
                              header=None,
                              names=range(6))

photodiodeDF_reduced = (photodiodeDF.iloc[10:, :3]).astype(float)

headers = photodiodeDF_reduced.iloc[0,:].tolist()

timeVector = photodiodeDF_reduced.iloc[:,0].to_numpy()
correlatedSignals = photodiodeDF_reduced.iloc[:,1].to_numpy()


#gets the sample rate from the time vector
sample_time = abs(timeVector[1] - timeVector[0])
sample_rate = 1/sample_time

#sets the lowpass cutoff frequency
cutoffFrequency = 100

b, a = signal.butter(N=10, Wn=cutoffFrequency, btype='lowpass', output='ba', fs=sample_rate)

correlatedSignals_filtered = signal.lfilter(b, a, correlatedSignals)

w = np.logspace(-2, np.log10(np.pi), 1000)
_, h = signal.freqz(b, a, worN=w)

mag_db = 20 * np.log10(np.maximum(np.abs(h), 1e-12))
phase_deg = np.unwrap(np.angle(h)) * 180 / np.pi


'''
fig, (ax1, ax2) = plt.subplots(2, 1, sharex=True, figsize=(8, 6))

ax1.semilogx(w, mag_db)
ax1.set_ylabel("Magnitude (dB)")
ax1.set_title("Discrete-Time Filter Frequency Response")
ax1.grid(True, which="both", linestyle="--", alpha=0.5)

ax2.semilogx(w, phase_deg)
ax2.set_xlabel("Frequency (rad/sample)")
ax2.set_ylabel("Phase (degrees)")
ax2.grid(True, which="both", linestyle="--", alpha=0.5)

plt.tight_layout()
plt.show()

#'''



fig2, (ax3, ax4) = plt.subplots(2, 1, sharex=True, figsize=(8, 6))

ax3.plot(timeVector, correlatedSignals)
ax3.set_ylabel("Photodiode Voltage")
ax3.set_title("Unfiltered Voltage")

ax4.plot(timeVector, correlatedSignals_filtered)
ax4.set_ylabel("Filtered Photodiode Voltage")
ax4.set_title("Filtered Voltage at fc: {cutoffFrequency}")

plt.tight_layout()
plt.show()

testpoint = 0




