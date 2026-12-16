from astropy.io import fits
import numpy as np

def integrated_spectrum(path):
    with fits.open("/content/drive/MyDrive/SBI-NPE_IMF_Inference/Empirical data/drpall-v3_1_1.fits") as drpall:
        with fits.open(path) as hdul:
            flux = hdul["FLUX"].data
            ivar = hdul["IVAR"].data
            wave = hdul["WAVE"].data
            mask = hdul["MASK"].data
            flux_header = hdul["FLUX"].header
            info = hdul["HEADER"].data
            gal_info = drpall["MANGA"].data

            # galaxy redshift
            ind = np.where(gal_info['mangaid'] == info["MANGAID"])  # finding the index for the galaxy using the MaNGA ID
            redshift = gal_info['nsa_z'][ind][0] # galaxy's redshift

            bluesn = flux["BLUESN2"]
            redsn = flux["REDSN2"]

            nx, ny, nwave = flux.shape     

            # defining 1 Re
            x_center = np.int(flux_header['CRPIX1']) - 1
            y_center = np.int(flux_header['CRPIX2']) - 1