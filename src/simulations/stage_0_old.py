"""
===================================================================================================================================================================================
stage0_diagnostics.py

Dependencies:
  numpy
  h5py

Output:
  Generate 100 spectrum's with representative old galaxy properties and save the spectra and corresponding stellar population properties and metadata in an HDF5 file.
===================================================================================================================================================================================
"""

import fsps
import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os
import sys
sys.path.append("/content/SBI-NPE_IMF_Inference/src")
#from data.extract_lsf import lsf_arr

from concurrent.futures import ProcessPoolExecutor

out_path = "/content/drive/MyDrive/SBI-NPE_IMF_Inference/Simulation data/Stage 0/old_stage_0_sims.h5"
n_spec = 100

n_workers = 4
sp = None

bins = 4460
wave_min, wave_max = 3600.0, 9500.0
wave_grid = np.logspace(np.log10(wave_min), np.log10(wave_max), bins)

logzsol = 0.362 # metallicity
sigma_smooth = 150 # velocity dispersion
tau = 1.0 # exponentially declining sfh timescale
tage = 12 # age
dust1 = 0.5 # young stellar light dust attenuation
dust2 = 0.3 # old stellar light attenuation

def init_workers():
    global sp
    sp = fsps.StellarPopulation(zcontinuous=1, add_neb_emission=True, add_neb_continuum=True, zred=0.0, imf_type=2, imf_upper_limit=300.0, imf_lower_limit=0.08, masscut=300,
                            add_stellar_remnants=True, nebemlineinspec=True, smooth_velocity=True)
    sp.params["sigma_smooth"] = sigma_smooth
    sp.params["smooth_lsf"] = False
    sp.params["logzsol"] = logzsol
    sp.params["imf2"] = 2.3
    sp.params["gas_logz"] = logzsol
    sp.params["sfh"] = 4
    sp.params["sf_trunc"] = 10.0
    sp.params["tau"] = tau
    sp.params["tage"] = tage
    sp.params["dust1"] = dust1
    sp.params["dust2"] = dust2

def generate_spectra(task):
    n, imf1, imf3 = task

    sp.params["imf1"] = imf1
    sp.params["imf3"] = imf3

    #sp.set_lsf(np.linspace(wave_min, wave_max, num=bins), lsf_arr)

    wave, spect = sp.get_spectrum(tage=12, peraa=True)

    target_mass = 2.068149837e10  # Solar masses
    current_mass = sp.stellar_mass
    mass_scaling = target_mass / current_mass
    spect = spect * mass_scaling
        
    sim_id = f"stage_0_old_{n}"
        
    good_wave = (wave >= wave_min) & (wave <= wave_max)
    wave = wave[good_wave]
    spect = spect[good_wave]
    spect = np.interp(wave_grid, wave, spect)

    parameters = ([imf1, imf3, logzsol, sigma_smooth, tau, tage, dust1, dust2])

    print(f"Generated spectrum number {n+1}/{n_spec}")

    return spect, parameters, sim_id

if __name__ == "__main__":
    rng = np.random.default_rng(seed=42)
    tasks = [(n, rng.uniform(0.3, 3.5), rng.uniform(1.3, 3.5)) for n in range(n_spec)]

    with ProcessPoolExecutor(max_workers=n_workers, initializer=init_workers) as executor:
        results = list(executor.map(generate_spectra, tasks))
        spectra = np.array([r[0] for r in results])
        parameters = np.array([r[1] for r in results])
        sim_ids = np.array([r[2] for r in results])

        param_names = ['imf1', 'imf3', 'logzsol', 'sigma_smooth', 'tau', 'tage', 'dust1', 'dust2']

        os.makedirs(os.path.dirname(out_path), exist_ok=True)

    with h5py.File(out_path, "w") as f:
        # metadata
        f.attrs["number_spectra"] = n_spec
        f.attrs["spectral_units"] = "Lsun/Angstrom"
        f.attrs["wavelength_units"] = "Angstrom"
        f.attrs["simulations_stage"] = "Stage_0_old"
        f.attrs["creation_date"] = pd.Timestamp.now().isoformat()

        f.create_dataset("wave_grid", data=wave_grid)
        f.create_dataset("spectra", data=spectra, compression="lzf")
        f.create_dataset("theta", data=parameters, compression="lzf")
        f.attrs["theta_names"] = np.array(param_names, dtype=h5py.string_dtype("utf-8"))
        f.create_dataset("sim_id", data=np.array(sim_ids, dtype=h5py.string_dtype("utf-8")))

# eventually save: spectrum, wave grid, 9 theta parameters, lsf array, injected noise, galaxy identifier, metadata about the file