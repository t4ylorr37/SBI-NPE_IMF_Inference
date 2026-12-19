from astropy.io import fits
import numpy as np
from astropy.cosmology import FlatLambdaCDM
import astropy.units as u
from astropy.constants import L_sun

cosmo = FlatLambdaCDM(H0=70, Om0=0.3)
L_SUN_ERG_S = L_sun.cgs.value 

drpall = fits.open("/content/drive/MyDrive/SBI-NPE_IMF_Inference/Empirical data/drpall-v3_1_1.fits")
dapall = fits.open("/content/drive/MyDrive/SBI-NPE_IMF_Inference/Empirical data/dapall-v3_1_1-3.1.0.fits")
firefly = fits.open("/content/drive/MyDrive/SBI-NPE_IMF_Inference/Empirical data/manga-firefly-globalprop-v3_1_1-miles (1).fits")

path = # all the logcubes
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
        idx_firefly2 = np.where(np.char.strip(header["MANGAID"]) == np.char.strip(gal_global_params["MANGAID"]))
        idx_drp = np.where(np.char.strip(header["MANGAID"]) == np.char.strip(drp["MANGAID"]))
        idx_dap = np.where(np.char.strip(header["MANGAID"]) == np.char.strip(dap["MANGAID"]))

        redshift = dap["NSA_Z"][idx_dap][0]
        ffmass = gal_basic_info["PHOTOMETRIC_MASS"][idx_firefly]
        ffage = gal_global_params["LW_AGE_1Re"][idx_firefly2]
        ffmetals = gal_global_params["LW_Z_1Re"][idx_firefly2]

        # 1 effective radius constraint
        Re = dap["NSA_ELPETRO_TH50_R"][idx_dap][0] # NSA elliptical Petrosian effective radius in the r-band; in arcseconds
        Re_pix = Re / 0.5
        x0 = float(flux_header['CRPIX1']) - 1
        y0 = float(flux_header['CRPIX2']) - 1
        x, y = np.indices(flux.shape[:2])
        pix_dist = np.sqrt((x0 - x)**2 + (y0 - y)**2)
        Re_mask = pix_dist <= Re_pix # Pixels within 1 effective radius

        # Constrain to only valid pixels
        valid_mask = (ivar > 0) & (mask == 0) & np.isfinite(flux)

        # Flux sum
        valid_3d_aperture = valid_mask & Re_mask[:, :, np.newaxis]
        flux_clean = np.where(valid_3d_aperture, flux, 0.0)
        flux_sum = np.sum(flux_clean, (0, 1)) # Sum of each wavelength across x and y axes of valid pixels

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

        # Change units to L☉/Å

        # Save data and FIREFLY params