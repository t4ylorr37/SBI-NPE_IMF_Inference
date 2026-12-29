"""
===================================================================================================================================================================================
stage0_diagnostics.py

Dependencies:
  numpy
  h5py

Output:
  lsf_arr contains a median LSF value for each bin on the log-spaced wavelength grid to smooth synthetic spectra with empirical line-spread-function values.
===================================================================================================================================================================================
"""

from astropy.io import fits
import numpy as np
import glob
import os

cube_fold = "/content/drive/MyDrive/SBI-NPE_IMF_Inference/Empirical data/logcube_files"
cube_paths = sorted(glob.glob(os.path.join(cube_fold, "*-LOGCUBE.fits.gz")))

rng = np.random.default_rng(seed=42)
cube_selected = rng.choice(cube_paths)

with fits.open(cube_selected) as hdul:
    lsf = hdul["LSFPOST"].data
    wave = hdul["WAVE"].data

    lsf_median = np.nanmedian(lsf, axis=(1, 2)) # median 1sigma post-pixellized LSF per wavelength

c = 299792.458  # km/s

lsf_velocity = (lsf_median / wave) * c

bins = 4460
wave_min, wave_max = 3600.0, 9500.0
wave_grid = np.logspace(np.log10(wave_min), np.log10(wave_max), bins)

lsf_arr = np.interp(wave_grid, wave, lsf_velocity)