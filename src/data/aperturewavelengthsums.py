from astropy.io import fits
import numpy as np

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

        idx_firefly = np.where(header["MANGAID"] == gal_basic_info["MANGAID"])
        idx_firefly2 = np.where(header["MANGAID"] == gal_global_params["MANGAID"])
        idx_drp = np.where(header["MANGAID"] == drp["MANGAID"])
        idx_dap = np.where(header["MANGAID"] == dap["MANGAID"])

        redshift = dap["NSA_Z"][idx_dap]
        ffmass = gal_basic_info["PHOTOMETRIC_MASS"][idx_firefly]
        ffage = gal_global_params["LW_AGE_1Re"][idx_firefly2]
        ffmetals = gal_global_params["LW_Z_1Re"][idx_firefly2]

        Re = dap["NSA_ELPETRO_TH50_R"][idx_dap] # NSA elliptical Petrosian effective radius in the r-band; in arcseconds
        Re_pix = Re / 0.5
        x0 = int(flux_header['CRPIX1']) - 1
        y0 = int(flux_header['CRPIX2']) - 1
        x, y = np.indices(flux.shape[1:])
        pix_dist = np.sqrt((x0 - x)**2 + (y0 - y)**2)
        Re_mask = pix_dist <= Re_pix # Pixels within 1 effective radius

        badbits = [SPPIXMASK_BITS(16, 17, 18, 19, 20, )]
        badmask_value = 0
        for b in badbits:
            badmask_value |= (1 << b)
        valid_mask = (ivar > 0) & ()
                    
# Aperture wavelength sum
# Shift to restframe
# Constrain wavelength range
# Change units to L☉/Å
# Save data and FIREFLY params