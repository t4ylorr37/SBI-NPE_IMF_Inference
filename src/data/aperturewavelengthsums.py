from astropy.io import fits
import numpy as np

def integrated_spectrum(path):
    with fits.open("/content/drive/MyDrive/SBI-NPE_IMF_Inference/Empirical data/manga-firefly-globalprop-v3_1_1-miles (1).fits") as firefly:
        with fits.open(path) as hdul:
            flux = hdul["FLUX"].data
            ivar = hdul["IVAR"].data
            wave = hdul["WAVE"].data # observed frame wavelength
            mask = hdul["MASK"].data

            gal_info = firefly["GALAXY_INFO"].data
            z = gal_info["REDSHIFT"]

            bluesn = flux["BLUESN2"]
            redsn = flux["REDSN2"]

            nx, ny, nwave = flux.shape

            

            