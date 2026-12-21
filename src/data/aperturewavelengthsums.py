from astropy.io import fits
import numpy as np
import h5py
import os
import glob
from tqdm.auto import tqdm
from astropy.cosmology import WMAP9 as cosmo # WMAP 9 Year is a built-in object describing a cosmology with the parameters from the nine-year WMAP results
import astropy.units as u
from astropy.constants import L_sun
from astropy.wcs import WCS
from astropy.coordinates import SkyCoord
import matplotlib.pyplot as plt
from scipy.ndimage import median_filter
from mangadap.util.covariance import Covariance
from dust_extinction.parameter_averages import O94

L_SUN_ERG_S = L_sun.cgs.value

dapall = fits.open("/content/drive/MyDrive/SBI-NPE_IMF_Inference/Empirical data/dapall-v3_1_1-3.1.0.fits")
firefly = fits.open("/content/drive/MyDrive/SBI-NPE_IMF_Inference/Empirical data/manga-firefly-globalprop-v3_1_1-miles (1).fits")

cube_fold = "/content/drive/MyDrive/SBI-NPE_IMF_Inference/Empirical data/logcube_files"
cube_paths = sorted(glob.glob(os.path.join(cube_fold, "*-LOGCUBE.fits.gz")))
out_path = "/content/drive/MyDrive/SBI-NPE_IMF_Inference/Empirical data/integrated_spec_files/integrated_spectra_init.h5"
path = "/content/drive/MyDrive/SBI-NPE_IMF_Inference/Empirical data/logcube_files/manga-11742-9102-LOGCUBE.fits.gz"

def integrated_spectrum(path):
    with fits.open(path) as hdul:
        # Reading in and re-ordering FLUX, IVAR, and MASK arrays from (wavelength, y, x) to (x, y, wavelength)
        flux = np.transpose(hdul["FLUX"].data, axes=(2, 1, 0))
        ivar = np.transpose(hdul["IVAR"].data, axes=(2, 1, 0))
        mask = np.transpose(hdul["MASK"].data, axes=(2, 1, 0))
        wave = hdul["WAVE"].data
        header = hdul["PRIMARY"].header
        flux_header = hdul["FLUX"].header
        dap = dapall[1].data
        gal_basic_info = firefly["GALAXY_INFO"].data
        gal_global_params = firefly["GLOBAL_PARAMETERS"].data

        idx_firefly = np.where(np.char.strip(header["MANGAID"]) == np.char.strip(gal_basic_info["MANGAID"]))
        idx_dap = np.where(np.char.strip(header["MANGAID"]) == np.char.strip(dap["MANGAID"]))

        redshift = dap["NSA_Z"][idx_dap][0]
        ebv = header["EBVGAL"] # Galactic reddening E(B-V)
        ffmass = gal_basic_info["PHOTOMETRIC_MASS"][idx_firefly][0]
        ffage = gal_global_params["LW_AGE_1Re"][idx_firefly][0]
        ffmetals = gal_global_params["LW_Z_1Re"][idx_firefly][0]
        mangaid = header["MANGAID"]
        pifu = header["PLATEIFU"]
        ra = flux_header["OBJRA"]
        dec = flux_header["OBJDEC"]

        # 1 effective radius constraint
        Re = dap["NSA_ELPETRO_TH50_R"][idx_dap][0] # NSA elliptical Petrosian effective radius in the r-band; in arcseconds
        ba = dap["NSA_ELPETRO_BA"][idx_dap][0] # NSA isophotal axial ratio from elliptical Petrosian analysis
        phi = dap["NSA_ELPETRO_PHI"][idx_dap][0] # NSA isophotal position angle from elliptical Petrosian analysis

        Re_pix = Re / 0.5
        wcs = WCS(flux_header).celestial

        galaxy_center = SkyCoord(ra = ra*u.deg, dec = dec*u.deg)
        x0, y0 = wcs.world_to_pixel(galaxy_center)
        x, y = np.indices(flux.shape[:2])

        dx = x - x0 # Coordinates relative to galaxy center
        dy = y - y0

        theta = np.deg2rad(phi) # Rotate coordinates by position angle
        x_rot = dx * np.cos(theta) + dy * np.sin(theta)
        y_rot = -dx * np.sin(theta) + dy * np.cos(theta)
        r_ell = np.sqrt(x_rot**2 + (y_rot / ba)**2 )# Elliptical effective radius
        Re_mask = r_ell <= Re_pix # Spaxels within 1 Re

        # Constrain to only valid voxels
        bad_bits = ((1 << 0) | (1 << 1) | (1 << 2) | (1 << 3) | (1 << 10))
        valid_mask = ((ivar > 0) & ((mask & bad_bits) == 0) & np.isfinite(flux))
        valid_3d_aperture = valid_mask & Re_mask[:, :, np.newaxis]
        aperture_indices = np.flatnonzero(Re_mask.T) # Spatial indices of spaxels in the aperture

        # Flux sum
        flux_clean = np.where(valid_3d_aperture, flux, 0.0)
        flux_sum = np.sum(flux_clean, (0, 1)) # Sum of each wavelength across x and y axes of valid pixels

        # Getting spatial correlation matrices for uncertainty quantification
        corr_waves = []
        corr_matrices = []
        corr_extensions = ["GCORREL", "RCORREL", "ICORREL", "ZCORREL"] # Sparse correlation matrices in the g, r, i, and z bands
        for c in corr_extensions:
            correlation = Covariance.from_fits(hdul, ivar_ext=None, covar_ext=c, impose_triu=True, correlation=True)
            corr_waves.append(hdul[c].header["BBWAVE"])
            rho = correlation.full()
            rho_ap = rho[aperture_indices, :][:, aperture_indices]
            corr_matrices.append(rho_ap)
        order = np.argsort(corr_waves)
        corr_waves = np.array(corr_waves)[order]
        corr_matrices = [corr_matrices[i] for i in order]

        # Integrated wavelength variance accounting for correlation
        right = np.clip(np.searchsorted(corr_waves, wave), 1, 3) # Find the two correlation matrices surrounding each wavelength
        left = right - 1
        t = (wave - corr_waves[left]) / (corr_waves[right] - corr_waves[left]) # Linear interpolation weights
        t = np.clip(t, 0, 1)
        sigma_sum_corr = np.zeros(len(wave))
        for k in range(len(wave)): # Interpolate the spatial correlation matrix
            rho_k = (
                (1 - t[k]) * corr_matrices[left[k]]
                + t[k] * corr_matrices[right[k]])
            ivar_ap = np.transpose(ivar, (1, 0, 2))[Re_mask.T]
            valid_ap = np.transpose(valid_3d_aperture, (1, 0, 2))[Re_mask.T]
            q_by_wavelength = np.zeros_like(ivar_ap, dtype=float)
            valid = valid_ap & (ivar_ap > 0) & np.isfinite(ivar_ap)
            q_by_wavelength[valid] = np.sqrt(1.0 / ivar_ap[valid])
            q = q_by_wavelength[:, k]
            variance_sum = q @ (rho_k @ q)
            sigma_sum_corr[k] = np.sqrt(max(variance_sum, 0))

        # Correct for galactic extinction
        extinction_model = O94(Rv=3.1)
        extinction_curve = extinction_model((1 / (wave * u.AA)).to(1 / u.micron))
        A_lambda = ebv * 3.1 * extinction_curve
        extinction_correction = 10**(0.4 * A_lambda)
        flux_corrected = flux_sum * extinction_correction
        sigma_sum_corr_corrected = (sigma_sum_corr * extinction_correction)

        # Shifting spectrum to restframe
        wave_rest = wave / (1.0 + redshift)
        flux_rest = flux_corrected * (1.0 + redshift)
        sigma_rest = sigma_sum_corr_corrected * (1.0 + redshift)

        # Constrain wavelength range & configure flux spectrum
        bins = 4460
        wave_min, wave_max = 3600.0, 10050.0
        wave_grid = np.logspace(np.log10(wave_min), np.log10(wave_max), bins)

        good_wave = (wave_rest >= wave_min) & (wave_rest <= wave_max)
        wave_trimmed = wave_rest[good_wave]
        flux_trimmed = flux_rest[good_wave]
        sigma_trimmed = sigma_rest[good_wave]

        flux_grid = np.interp(wave_grid, wave_trimmed, flux_trimmed, left=np.nan, right=np.nan) # Wavelength flux grid shifted to rest, trimmed to range, and interpolated to a common grid
        sigma_grid = np.interp(wave_grid, wave_trimmed, sigma_trimmed, left=np.nan, right=np.nan) # Variance grid
        
        # Change units to L☉/Å
        dist_Lum_cm = cosmo.luminosity_distance(redshift).to(u.cm).value
        conversion_factor = (4 * np.pi * dist_Lum_cm**2 * 1e-17 / L_SUN_ERG_S)
        lum_lsun = flux_grid * conversion_factor # Galaxy's measured luminosity density at each wavelength
        sigma_luminosity = sigma_grid * conversion_factor
        snr = np.divide(lum_lsun, sigma_luminosity, out=np.full_like(lum_lsun, np.nan), where=sigma_luminosity > 0) # Integrated s/n
        uncertainty_mask = (np.isfinite(lum_lsun) & np.isfinite(snr) & np.isfinite(sigma_luminosity) & (sigma_luminosity > 0))

        print(mangaid, pifu)

        # Save data and FIREFLY params
        return mangaid, pifu, wave_grid, lum_lsun, ffmass, ffmetals, ffage, sigma_luminosity, snr, uncertainty_mask

mangaid, pifu, wave_grid, lum_lsun, ffmass, ffmetals, ffage, sigma_luminosity, snr, uncertainty_mask = integrated_spectrum(path)
    
# sigma_luminosity = how uncertain luminosity density is at each point in the spectrum. L☉/Å
# snr = how strong the measured signal is relative to the uncertainty.
# uncertainty_mask identifies which wavelength points have valid, usable uncertainty measurements. Boolean

def initialize_hdf5(f, wave_grid):
    n_bins = len(wave_grid)
    f.create_dataset("wave_grid", data=wave_grid) # Shared wavelength grid
    spectral_datasets = ["spectra", "uncertainties", "snr", "uncertainty_masks"] # Spectral datasets
    for name in spectral_datasets:
        dtype = np.bool_ if name == "uncertainty_masks" else np.float32
        f.create_dataset(name, shape=(0, n_bins), maxshape=(None, n_bins), chunks=(1, n_bins), dtype=dtype, compression="lzf")
    string_dtype = h5py.string_dtype(encoding="utf-8") # Metadata datasets
    metadata = {"mangaid": string_dtype, "plateifu": string_dtype, "source_file": string_dtype, "firefly_mass": np.float64, "firefly_metallicity": np.float64, "firefly_age": np.float64}
    for name, dtype in metadata.items():
        f.create_dataset(name, shape=(0,), maxshape=(None,), dtype=dtype)

fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(wave_grid, lum_lsun, lw=0.8, color="k")
ax.set_xlabel("Rest-frame wavelength [Å]")
ax.set_ylabel(r"$L_\lambda$ [$L_\odot$ / Å]")
ax.set_title(f"MaNGA {pifu.strip()} {mangaid.strip()}")

text = (f"FIREFLY estimates\n"
        f"Mass (log(M☉)): {ffmass:.3g}\n"
        f"LW age (log(Gyr)): {ffage:.3g}\n"
        f"LW Z ([Z/H]): {ffmetals:.3g}")
ax.text(0.97, 0.97, text, transform=ax.transAxes, ha="right", va="top",
        fontsize=10, bbox=dict(boxstyle="round", facecolor="white", alpha=0.85))

plt.tight_layout()

save_path = "/content/drive/MyDrive/SBI-NPE_IMF_Inference/Empirical data/final2_test_integrated_spectrum_manga-11942-12705.png"
fig.savefig(save_path, dpi=300, bbox_inches="tight")
plt.show()

figa, axa = plt.subplots(figsize=(12, 4))
axa.plot(wave_grid, snr, lw=0.7)
axa.set_xlabel("Observed wavelength [Å]")
axa.set_ylabel("S/N")
axa.set_title("Wavelength Dependent Integrated Spectrum S/N")
plt.tight_layout()
save_path = "/content/drive/MyDrive/SBI-NPE_IMF_Inference/Empirical data/final2_test_snr_spectrum_manga-11942-12705.png"
figa.savefig(save_path, dpi=300, bbox_inches="tight")
plt.show()