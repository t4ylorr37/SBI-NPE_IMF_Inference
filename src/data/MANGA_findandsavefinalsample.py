"""
===================================================================================================================================================================================
MANGA_findandsavefinalsample.py

Dependencies:
  numpy
  astropy
  pathlib

Output:
  A text file containing the index data for the final high-quality sample of MaNGA galaxy targets
===================================================================================================================================================================================
"""
import astropy
import numpy as np
from astropy.io import fits

hdul = astropy.io.fits.open("/content/drive/MyDrive/SBI-NPE_IMF_Inference/Empirical data/drpall-v3_1_1.fits")
hdul.info()
data = hdul[1].data
print(hdul[1].columns.names)

mangaid  = np.char.strip(data['MANGAID'].astype(str)) # Turn fits columns into normal numpy strings and remove leading spaces
plateifu = np.char.strip(data['PLATEIFU'].astype(str))
redsn = data['REDSN2']
bluesn = data['BLUESN2']
quality = data['DRP3QUAL']

ids, pifus = [], [] # Create a list of IDs and a list of plate IFUs from the text file.
with open("/content/drive/MyDrive/SBI-NPE_IMF_Inference/Empirical data/MaNGA_targetsample_1.txt","r") as f:
    for line in f:
        parts = line.split()
        if len(parts) >= 2: # Skip blank lines.
            ids.append(parts[0])
            pifus.append(parts[1])

badbits = [2, 3, 5, 8, 9, 10, 12, 13, 14, 30]
badmask_value = 0
for b in badbits:
    badmask_value |= (1 << b) # data has an unallowed flag

badqual = (quality & badmask_value) > 0
goodqual = ~badqual

print(len(ids))
print(len(pifus))

insample = np.isin(mangaid, ids) & np.isin(plateifu, pifus)
snmask = (redsn >= 20) & (bluesn >= 20)
sample = data[insample & snmask & goodqual]
print(len(sample))

# import FIREFLY catalog data for other galaxy sample values
hdu = astropy.io.fits.open("/content/drive/MyDrive/SBI-NPE_IMF_Inference/Empirical data/manga-firefly-globalprop-v3_1_1-miles (1).fits")
gal_info = hdu["GALAXY_INFO"].data
global_params = hdu["GLOBAL_PARAMETERS"].data

ff_pifu = np.char.strip(gal_info["PLATEIFU"].astype(str))
sample_pifus = np.char.strip(sample["PLATEIFU"].astype(str))
sample_ids = np.char.strip(sample["MANGAID"].astype(str))

# keep galaxies in both catalogs, in the sample's order
lookup = {p: i for i, p in enumerate(ff_pifu)} # look for plate ifu in the entire dataset
keep = np.array([p in lookup for p in sample_pifus]) # look for plate ifu in the entire data set in the plate ifus of the sample
idx = np.array([lookup[p] for p in sample_pifus[keep]]) # finds the plate index of the sample galaxy in the firefly catalog

sample_pifus = sample_pifus[keep]
sample_ids = sample_ids[keep]
sample_bluesn = sample['BLUESN2'][keep]
sample_redsn = sample['REDSN2'][keep]
sample_mass = gal_info["PHOTOMETRIC_MASS"][idx]
sample_age = global_params["LW_AGE_1Re"][idx]
sample_metal = global_params["LW_Z_1Re"][idx]

print(len(sample), "in sample;", keep.sum(), " in FIREFLY")

out_folder = "/content/drive/MyDrive/SBI-NPE_IMF_Inference/Empirical data/MaNGA_targetsample_final.txt"
header = "plateifu mangaid bluesn redsn mass age metal"
np.savetxt(out_folder, np.column_stack([sample_pifus, sample_ids, sample_bluesn, sample_redsn, sample_mass, sample_age, sample_metal]), fmt="%s", header=header)
