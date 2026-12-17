from astropy.io import fits
import numpy as np

path = x # all the logcubes
def integrated_spectrum(path):
    with fits.open("/content/drive/MyDrive/SBI-NPE_IMF_Inference/Empirical data/drpall-v3_1_1.fits") as drpall:
        with fits.open(path) as hdul:
            flux = hdul["FLUX"].data
            ivar = hdul["IVAR"].data
            wave = hdul["WAVE"].data
            mask = hdul["MASK"].data
            flux_header = hdul["FLUX"].header
            header = hdul["HEADER"].data

            gal_info = drpall["MANGA"].data
            idx = np.where(gal_info['mangaid'] == header["MANGAID"])

            redshift = gal_info["NSA_Z"][idx]
            bluesn
            redsn
            half_light_rad = gal_info["NSA_ELPETRO_TH50_R"][idx] # Elliptical Petrosian 50% light radius in SDSS r-band, in arcsec
            axis_ratio = gal_info["NSA_ELPETRO_BA"][idx] # Axis ratio used for elliptical apertures

        # Defining 1 Re
            x0 = np.int(flux_header['CRPIX1']) - 1
            y0 = np.int(flux_header['CRPIX2']) - 1

            Re = half_light_rad * np.sqrt(axis_ratio)
            Re_pix = Re / 0.5

            y, x = np.indices(flux.shape[:])
            pix_dist = np.sqrt((x0 - x)**2 + (y0 - y)**2)

            Re_mask = pix_dist <= Re_pix # Pixels within 1 effective radius

        # Defining valid pixels
        # Aperture wavelength sum
        # Shift to restframe
        # Constrain wavelength range
        # Change units to L☉/Å
        # Save data and FIREFLY params