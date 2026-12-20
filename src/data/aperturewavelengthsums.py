from astropy.io import fits
import numpy as np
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

        drp = drpall["MANGA"].data
        dap = dapall[1].data
        gal_basic_info = firefly["GALAXY_INFO"].data
        gal_global_params = firefly["GLOBAL_PARAMETERS"].data

        idx_firefly = np.where(np.char.strip(header["MANGAID"]) == np.char.strip(gal_basic_info["MANGAID"]))
        idx_dap = np.where(np.char.strip(header["MANGAID"]) == np.char.strip(dap["MANGAID"]))

        redshift = dap["NSA_Z"][idx_dap][0]
        ebv = header["EBVGAL"]
        ffmass = gal_basic_info["PHOTOMETRIC_MASS"][idx_firefly][0]
        ffage = gal_global_params["LW_AGE_1Re"][idx_firefly][0]
        ffmetals = gal_global_params["LW_Z_1Re"][idx_firefly][0]
        mangaid = header["MANGAID"]
        pifu = header["PLATEIFU"]
        ra = flux_header["OBJRA"]
        dec = flux_header["OBJDEC"]

        correl = hdul["GCORREL"].data
        correlation = Covariance.from_fits(hdul, ivar_ext=None, covar_ext="GCORREL", impose_triu=True, correlation=True)
        rho = correlation.toarray()

        print("Correlation matrix shape:", rho.shape)
        print("Spatial dimensions:", flux.shape[:2])
        print("Diagonal approximately unity:", np.allclose(np.diag(rho), 1.0))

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

        aperture_indices = np.flatnonzero(Re_mask.ravel()) # Flattened indices of every spaxel in the aperture
        rho_ap = rho[np.ix_(aperture_indices, aperture_indices)] # Correlation between spaxels in the aperture

        # Constrain to only valid voxels
        bad_bits = ((1 << 0) | (1 << 3) | (1 << 10))
        valid_mask = ((ivar > 0) & ((mask & bad_bits) == 0) & np.isfinite(flux))

        print("Total aperture spaxels:", Re_mask.sum())
        print("Valid spaxels:", valid_mask[:, :, 0][Re_mask].sum())

        valid_3d_aperture = valid_mask & Re_mask[:, :, np.newaxis]

        # Flux sum
        flux_clean = np.where(valid_3d_aperture, flux, 0.0)
        flux_sum = np.sum(flux_clean, (0, 1)) # Sum of each wavelength across x and y axes of valid pixels

        #var_sum = np.sum(np.where(valid_3d_aperture, 1.0 / np.where(ivar > 0, ivar, 1.0), 0.0), axis=(0, 1)) # variance per channel of the summed spectra

        # Integrated wavelength variance accounting for correlation
        var_sum_corr = np.zeros(wave.size)
        for k in range(wave.size):
            valid_k = valid_3d_aperture[:, :, k].ravel()[aperture_indices]
            ivar_k = ivar[:, :, k].ravel()[aperture_indices]
            var_k = np.zeros(len(aperture_indices))
            var_k[valid_k] = 1.0 / ivar_k[valid_k]
            q = np.sqrt(var_k)
            var_sum_corr[k] = q @ rho_ap @ q # Covarience corrected variance of the spectrum

        sigma_sum_corr = np.sqrt(var_sum_corr) # Uncertainty sum of the spectra
        snr_corr = np.divide(flux_sum, sigma_sum_corr, out=np.full_like(flux_sum, np.nan), where=sigma_sum_corr > 0) # Integrated s/n

        figa, axa = plt.subplots(figsize=(12, 4))
        axa.plot(wave, snr_corr, lw=0.7)
        axa.set_xlabel("Observed wavelength [Å]")
        axa.set_ylabel("Signal-to-noise ratio")
        axa.set_title("Integrated Spectrum S/N with Spatial Covariance")
        plt.tight_layout()
        save_path = "/content/drive/MyDrive/SBI-NPE_IMF_Inference/Empirical data/test_snr_spectrum_manga-11983-3702.png" # CHANGE
        figa.savefig(save_path, dpi=300, bbox_inches="tight")
        plt.show()

        # Shifting spectrum to restframe
        wave_rest = wave / (1.0 + redshift)
        flux_rest = flux_sum * (1.0 + redshift)

        # Correct for galactic extinction
        extinction_model = O94(Rv=3.1)
        extinction_curve = extinction_model((1 / (wave * u.AA)).to(1 / u.micron))
        A_lambda = ebv * 3.1 * extinction_curve
        extinction_correction = 10**(0.4 * A_lambda)
        flux_corrected = flux_sum * extinction_correction
        sigma_sum_corr_corrected = (sigma_sum_corr * extinction_correction)

        # Constrain wavelength range & configure flux spectrum
        bins = 4460
        wave_min, wave_max = 3600.0, 10050.0
        wave_grid = np.logspace(np.log10(wave_min), np.log10(wave_max), bins)

        good_wave = (wave_rest >= wave_min) & (wave_rest <= wave_max)
        wave_trimmed = wave_rest[good_wave]
        flux_trimmed = (flux_corrected[good_wave] * (1 + redshift))
        sigma_trimmed = (sigma_sum_corr_corrected[good_wave] * (1 + redshift))

        flux_grid = np.interp(wave_grid, wave_trimmed, flux_trimmed, left=np.nan, right=np.nan) # Wavelength flux grid shifted to rest, trimmed to range, and interpolated to a common grid
        sigma_grid = np.interp(wave_grid, wave_trimmed, sigma_trimmed, left=np.nan, right=np.nan) # Variance grid
        
        # Change units to L☉/Å
        dist_Lum_cm = cosmo.luminosity_distance(redshift).to(u.cm).value
        conversion_factor = (4 * np.pi * dist_Lum_cm**2 * 1e-17 / L_SUN_ERG_S)
        lum_lsun = flux_grid * conversion_factor
        sigma_luminosity = sigma_grid * conversion_factor
        snr = np.divide(lum_lsun, sigma_luminosity, out=np.full_like(lum_lsun, np.nan), where=sigma_luminosity > 0)
        uncertainty_mask = (np.isfinite(snr) & np.isfinite(sigma_luminosity) & (sigma_luminosity > 0))

        # Save data and FIREFLY params
        return mangaid, pifu, wave_grid, lum_lsun, ffmass, ffmetals, ffage, sigma_sum_corr, snr, uncertainty_mask

# Plotting one test spectrum
mangaid, pifu, wave_grid, lum, ffmass, ffmetals, ffage, sigma_sum_corr, snr, uncertainty_mask = integrated_spectrum(path)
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

save_path = "/content/drive/MyDrive/SBI-NPE_IMF_Inference/Empirical data/test_integrated_spectrum_manga-11983-3702.png"
fig.savefig(save_path, dpi=300, bbox_inches="tight")
plt.show()