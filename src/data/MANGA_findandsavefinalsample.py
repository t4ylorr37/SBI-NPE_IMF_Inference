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
snmask = (redsn >= 400) & (bluesn >= 400)
sample = data[insample & snmask & goodqual]
print(len(sample))