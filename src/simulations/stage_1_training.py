"""
===================================================================================================================================================================================
stage_1_training.py

Dependencies:
  fsps
  h5py
  numpy
  os
  sys

Output:
  One HDF5 file containing the stage training spectra and corresponding population parameters and metadata.
===================================================================================================================================================================================
"""

import fsps
import h5py
import numpy as np
import os

from concurrent.futures import ProcessPoolExecutor

out_path = os.path.expanduser("~/NPE-IMF/Simulation data/Stage 1/Training/stage_1_training.h5")
os.makedirs(os.path.dirname(out_path), exist_ok=True)

param_names = ['imf1', 'imf3', 'logzsol', 'sigma_smooth', 'tau', 'tage', 'dust1', 'dust2']
n_spec = 9000

n_workers = 22
sp = None
s_logzsol = None
s_sigma_smooth = None
s_tau = None
s_tage = None
s_dust1 = None
s_dust2 = None

bins = 4460
wave_min, wave_max = 3600.0, 9500.0
wave_grid = np.logspace(np.log10(wave_min), np.log10(wave_max), bins)

old_logzsol = 1.9 # metallicity
old_sigma_smooth = 180 # velocity dispersion
old_tau = 1.0 # exponentially declining sfh timescale
old_tage = 9.3 # age
old_dust1 = 0.0 # young stellar light dust attenuation
old_dust2 = 1.0 # old stellar light attenuation

young_logzsol = 0.427 # metallicity
young_sigma_smooth = 40 # velocity dispersion
young_tau = 1.0 # exponentially declining sfh timescale
young_tage = 2 # age
young_dust1 = 1.0 # young stellar light dust attenuation
young_dust2 = 0.0 # old stellar light attenuation

def init_workers(start):
    global sp
    global s_logzsol, s_sigma_smooth, s_tau, s_tage, s_dust1, s_dust2
    sp = fsps.StellarPopulation(zcontinuous=1, add_neb_emission=True, add_neb_continuum=True, zred=0.0, imf_type=2, imf_upper_limit=300.0, imf_lower_limit=0.08, masscut=300,
                            add_stellar_remnants=True, nebemlineinspec=True, smooth_velocity=True)
    sp.params["smooth_lsf"] = False
    sp.params["imf2"] = 2.3
    sp.params["sfh"] = 4
    sp.params["sf_trunc"] = 10.0

    if start < 4500:
        sp.params["sigma_smooth"] = old_sigma_smooth
        sp.params["logzsol"] = old_logzsol
        sp.params["gas_logz"] = old_logzsol
        sp.params["tau"] = old_tau
        sp.params["tage"] = old_tage
        sp.params["dust1"] = old_dust1
        sp.params["dust2"] = old_dust2

        s_logzsol = old_logzsol
        s_sigma_smooth = old_sigma_smooth
        s_tau = old_tau
        s_tage = old_tage
        s_dust1 = old_dust1
        s_dust2 = old_dust2
    else:
        sp.params["sigma_smooth"] = young_sigma_smooth
        sp.params["logzsol"] = young_logzsol
        sp.params["gas_logz"] = young_logzsol
        sp.params["tau"] = young_tau
        sp.params["tage"] = young_tage
        sp.params["dust1"] = young_dust1
        sp.params["dust2"] = young_dust2

        s_logzsol = young_logzsol
        s_sigma_smooth = young_sigma_smooth
        s_tau = young_tau
        s_tage = young_tage
        s_dust1 = young_dust1
        s_dust2 = young_dust2

def generate_spectra(task):
    n, imf1, imf3, mass = task

    sp.params["imf1"] = imf1
    sp.params["imf3"] = imf3

    #sp.set_lsf(np.linspace(wave_min, wave_max, num=bins), lsf_arr)

    wave, spect = sp.get_spectrum(tage=s_tage, peraa=True)

    target_mass = mass  # Solar masses
    current_mass = sp.stellar_mass
    mass_scaling = target_mass / current_mass
    spect = spect * mass_scaling
        
    sim_id = f"stage_1_training_{n}"
        
    good_wave = (wave >= wave_min) & (wave <= wave_max)
    wave = wave[good_wave]
    spect = spect[good_wave]
    spect = np.interp(wave_grid, wave, spect)

    parameters = ([imf1, imf3, s_logzsol, s_sigma_smooth, s_tau, s_tage, s_dust1, s_dust2])

    print(f"Generated spectrum number {n+1}/{n_spec}")

    return spect, parameters, sim_id

if __name__ == "__main__":
    rng = np.random.default_rng(seed=42)
    tasks = [(n, rng.uniform(0.3, 3.5), rng.uniform(1.3, 3.5), rng.uniform(1.7e9, 4.7e11)) for n in range(n_spec)]
    batch = 500

    os.makedirs(os.path.dirname(out_path), exist_ok=True)

    with h5py.File(out_path, "a") as f:

        # metadata
        f.attrs["number_spectra"] = n_spec
        f.attrs["spectral_units"] = "Lsun/Angstrom"
        f.attrs["wavelength_units"] = "Angstrom"
        f.attrs["simulations_stage"] = "Stage_1_training"

        if "spectra" not in f:
            f.create_dataset("wave_grid", data=wave_grid)
            f.create_dataset("spectra", shape=(0, bins), maxshape=(n_spec, bins), chunks=(50, bins), dtype="float32", compression="lzf")
            f.create_dataset("theta", shape=(0, len(param_names)), maxshape=(n_spec, len(param_names)), chunks=(500, len(param_names)), compression="lzf", dtype="float64")
            f.attrs["theta_names"] = np.array(param_names, dtype=h5py.string_dtype("utf-8"))
            f.create_dataset("sim_id", shape=(0,), maxshape=(n_spec,), dtype=h5py.string_dtype("utf-8"))

            f.attrs["n_done"] = 0
            f.flush()

        start = int(f.attrs["n_done"])
        for name in ["spectra", "theta", "sim_id"]:
            f[name].resize(start, axis=0)
    print(f"Resuming from {start}/{n_spec}")

    with ProcessPoolExecutor(max_workers=n_workers, initializer=init_workers, initargs=(start,)) as executor:
        for i in range(start, n_spec, batch):
            chunk = tasks[i:i+batch]
            results = list(executor.map(generate_spectra, chunk, chunksize=1))
            k = len(results)

            with h5py.File(out_path, "a") as f:
                for name, data in [("spectra", np.array([r[0] for r in results], dtype="float32")),
                                    ("theta", np.array([r[1] for r in results])),
                                    ("sim_id", np.array([r[2] for r in results], dtype=object))]:
                    ds = f[name]
                    ds.resize(ds.shape[0] + k, axis=0)
                    ds[-k:] = data
                f.attrs["n_done"] = i + k
                f.flush()