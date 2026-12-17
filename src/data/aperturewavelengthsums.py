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

            bluesn = flux["BLUESN2"]
            redsn = flux["REDSN2"]

            # galaxy redshift
            idx = np.where(gal_info['mangaid'] == header["MANGAID"])
            redshift = gal_info['nsa_z'][idx][0]  

            # defining 1 Re
            x_center = np.int(flux_header['CRPIX1']) - 1
            y_center = np.int(flux_header['CRPIX2']) - 1