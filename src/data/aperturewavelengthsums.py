from astropy.io import fits
import numpy as np
from astropy.cosmology import WMAP9 as cosmo # WMAP 9 Year is a built-in object describing a cosmology with the parameters from the nine-year WMAP results
import astropy.units as u
from astropy.constants import L_sun
import matplotlib.pyplot as plt
from scipy.ndimage import median_filter

L_SUN_ERG_S = L_sun.cgs.value

drpall = fits.open("/content/drive/MyDrive/SBI-NPE_IMF_Inference/Empirical data/drpall-v3_1_1.fits")
dapall = fits.open("/content/drive/MyDrive/SBI-NPE_IMF_Inference/Empirical data/dapall-v3_1_1-3.1.0.fits")
firefly = fits.open("/content/drive/MyDrive/SBI-NPE_IMF_Inference/Empirical data/manga-firefly-globalprop-v3_1_1-miles (1).fits")

path = "/content/drive/MyDrive/SBI-NPE_IMF_Inference/Empirical data/logcube_files/manga-11983-3702-LOGCUBE.fits.gz"
def integrated_spectrum(path):
    with fits.open(path) as hdul:
        # Reading in and re-ordering FLUX, IVAR, and MASK arrays from (wavelength, y, x) to (x, y, wavelength)
        flux = np.transpose(hdul["FLUX"].data, axes=(2, 1, 0))
        ivar = np.transpose(hdul["IVAR"].data, axes=(2, 1, 0))
        mask = np.transpose(hdul["MASK"].data, axes=(2, 1, 0))
        wave = hdul["WAVE"].data
        header = hdul["PRIMARY"].header
        flux_header = hdul["FLUX"].header

        print(f"flux shape (x, y, wave): {flux.shape} wave shape: {wave.shape}")

        drp = drpall["MANGA"].data
        dap = dapall[1].data
        gal_basic_info = firefly["GALAXY_INFO"].data
        gal_global_params = firefly["GLOBAL_PARAMETERS"].data

        idx_firefly = np.where(np.char.strip(header["MANGAID"]) == np.char.strip(gal_basic_info["MANGAID"]))
        idx_drp = np.where(np.char.strip(header["MANGAID"]) == np.char.strip(drp["MANGAID"]))
        idx_dap = np.where(np.char.strip(header["MANGAID"]) == np.char.strip(dap["MANGAID"]))

        redshift = dap["NSA_Z"][idx_dap][0]
        ffmass = gal_basic_info["PHOTOMETRIC_MASS"][idx_firefly][0]
        ffage = gal_global_params["LW_AGE_1Re"][idx_firefly][0]
        ffmetals = gal_global_params["LW_Z_1Re"][idx_firefly][0]
        mangaid = header["MANGAID"]
        pifu = header["PLATEIFU"]

        # 1 effective radius constraint
        Re = dap["NSA_ELPETRO_TH50_R"][idx_dap][0] # NSA elliptical Petrosian effective radius in the r-band; in arcseconds
        Re_pix = Re / 0.5
        x0 = float(flux_header['CRPIX1']) - 1
        y0 = float(flux_header['CRPIX2']) - 1
        x, y = np.indices(flux.shape[:2])
        pix_dist = np.sqrt((x0 - x)**2 + (y0 - y)**2)
        Re_mask = pix_dist <= Re_pix # Pixels within 1 effective radius

        # Constrain to only valid voxels
        valid_mask = (ivar > 0) & (mask == 0) & np.isfinite(flux)
        valid_3d_aperture = valid_mask & Re_mask[:, :, np.newaxis]

        safe_ivar = np.where(valid_3d_aperture, ivar, 1.0) # Cube shaped array of ivar in the aperture and 1 outside of it
        var_sum = np.sum(np.where(valid_3d_aperture, 1.0 / safe_ivar, 0.0), axis=(0, 1)) # Summed variance over both spatial axes per wavelength bin, using only valid voxels
        n_spax = valid_3d_aperture.sum(axis=(0, 1)) # Valid spaxels in each wavelength bin
        print(f"number of spaxels in each wavelength bin: {n_spax.shape}")

        # Channels summed variance divided by number of contributing spaxels, mean varience for the channel
        var_per = np.where(n_spax > 0, var_sum / np.maximum(n_spax, 1), np.nan)

        log_v = np.log10(var_per) # base 10 log of the mean variance
        baseline = median_filter(np.nan_to_num(log_v, nan=np.nanmedian(log_v)), size=101, mode="nearest") # Smooth curve that ignores spikes
        resid = log_v - baseline # Every channels deviation from the smooth trend
        # Robust standard dev of each channel which takes the median absolute deviation multiplied by standard dev for Gaussian noise
        sigma = 1.4826 * np.nanmedian(np.abs(resid - np.nanmedian(resid)))

        # A wavelength bin is flagged if its deviation from the baseline is > 3σ, or if the varience is invalid
        noise_flag = (resid > 3.0 * sigma) | ~np.isfinite(var_per)
        grow = 2
        noise_flag = noise_flag | (np.convolve(noise_flag.astype(float), np.ones(2*grow + 1), mode="same") > 0)
        no_noise = ~noise_flag

        valid_3d_aperture = no_noise & valid_mask & Re_mask[:, :, np.newaxis]

        # Flux sum
        flux_clean = np.where(valid_3d_aperture, flux, 0.0)
        flux_sum = np.sum(flux_clean, (0, 1)) # Sum of each wavelength across x and y axes of valid pixels

        print(f"valid pixles in aperture: {valid_3d_aperture.sum()} aperature sum array dimensions: {valid_3d_aperture.shape} flux sum shape: {flux_sum.shape}")

        # Shifting spectrum to restframe
        wave_rest = wave / (1.0 + redshift)
        flux_rest = flux_sum * (1.0 + redshift)

        # Constrain wavelength range & configure flux spectrum
        bins = 4460
        wave_min, wave_max = 3600.0, 10050.0
        wave_grid = np.logspace(np.log10(wave_min), np.log10(wave_max), bins)

        good_wave = (wave_rest >= wave_min) & (wave_rest <= wave_max)
        wave_trimmed = wave_rest[good_wave]
        flux_trimmed = flux_rest[good_wave]

        flux_grid = np.interp(wave_grid, wave_trimmed, flux_trimmed, left=np.nan, right=np.nan) # Wavelength flux grid shifted to rest, trimmed to range, and interpolated to a common grid

        print(f"flux grid shape: {flux_grid.shape}")

        # Change units to L☉/Å
        dist_Lum_cm = cosmo.luminosity_distance(redshift).to(u.cm).value
        flux_cgs = flux_grid * 1e-17 # erg/s/cm^2/A
        lum_erg = flux_cgs * 4.0 * np.pi * dist_Lum_cm**2 # erg/s/A
        lum_lsun = lum_erg / L_SUN_ERG_S # Lsun/A

        #print(f"lum_lsun shape: {lum_lsun.shape}")

        # Save data and FIREFLY params
        return mangaid, pifu, wave_grid, lum_lsun, ffmass, ffmetals, ffage

# Plotting one test spectrum
mangaid, pifu, wave_grid, lum, ffmass, ffmetals, ffage = integrated_spectrum(path)
fig, ax = plt.subplots(figsize=(10, 5))
ax.plot(wave_grid, lum, lw=0.8, color="k")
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

save_path = "/content/drive/MyDrive/SBI-NPE_IMF_Inference/Empirical data/skylinesremoved_test_spectrum_manga-11983-3702.png"
fig.savefig(save_path, dpi=300, bbox_inches="tight")
plt.show()