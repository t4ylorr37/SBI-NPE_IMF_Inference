import fsps
import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import os

out_path = "/content/drive/MyDrive/SBI-NPE_IMF_Inference/Simulation data/Stage 0/old_stage_0_sims.h5"
n_spec = 1
rng = np.random.default_rng(seed=42)

bins = 4460
wave_min, wave_max = 3600.0, 9500.0
wave_grid = np.logspace(np.log10(wave_min), np.log10(wave_max), bins)

sp = fsps.StellarPopulation(zcontinuous=1, add_neb_emission=True, add_neb_continuum=True, zred=0.0, imf_type=2, imf_upper_limit=300.0, imf_lower_limit=0.08, masscut=300,
                            add_stellar_remnants=True, nebemlineinspec=True, smooth_velocity=True)

def generate_spectra():
    spectrum = []
    parameters = []

    sim_ids = []
    for n in range(n_spec):
        sp.params["sigma_smooth"] = 150
        sp.params["smooth_lsf"] = False
        sp.params["logzsol"] = 0.362
        sp.params["imf2"] = 2.3
        sp.params["gas_logz"] = 0.362
        sp.params["sfh"] = 4
        sp.params["sf_trunc"] = 10.0
        sp.params["tau"] = 1.0
        sp.params["tage"] = 12
        sp.params["dust1"] = 0.5
        sp.params["dust2"] = 0.3
        sp.params["afe"] = 0.2

        logzsol = 0.362 # metallicity
        sigma_smooth = 150 # velocity dispersion
        tau = 1.0 # exponentially declining sfh timescale
        tage = 12 # age
        dust1 = 0.5 # young stellar light dust attenuation
        dust2 = 0.3 # old stellar light attenuation
        afe = 0.2 # alpha abundance

        imf1 = rng.uniform(0.3, 3.5)
        imf3 = rng.uniform(1.3, 3.5)
        sp.params["imf1"] = imf1
        sp.params["imf3"] = imf3

        wave, spect = sp.get_spectrum(tage=12, peraa=True)
        print("Formed mass:", sp.formed_mass)
        print("Surviving stellar mass:", sp.stellar_mass)
        print("Dust mass:", sp.dust_mass)
        print("Resolution", sp.resolutions)
        print("Current sfr", sp.sfr)
        print("Wavelengths", sp.wavelengths)

        target_mass = 1e10  # Solar masses
        current_mass = sp.stellar_mass
        mass_scaling = target_mass / current_mass
        spect = spect * mass_scaling
        
        sim_id = f"stage_0_old_{n}"
        
        good_wave = (wave >= wave_min) & (wave <= wave_max)
        wave = wave[good_wave]
        spect = spect[good_wave]
        spect = np.interp(wave_grid, wave, spect)

        sim_ids.append(sim_id)
        spectrum.append(spect)
        parameters.append([imf1, imf3, logzsol, sigma_smooth, tau, tage, dust1, dust2, afe])

        print(f"Generated spectrum number {n+1}/{n_spec}")

    return wave_grid, np.array(spectrum), np.array(parameters), np.array(sim_ids)

wave, spectra, parameters, sim_ids = generate_spectra()
param_names = ['imf1', 'imf3', 'logzsol', 'sigma_smooth', 'tau', 'tage', 'dust1', 'dust2', 'afe']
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