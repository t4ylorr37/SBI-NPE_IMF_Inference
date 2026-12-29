"""
===================================================================================================================================================================================
restrict_sample.py

Dependencies:
  numpy
  h5py

Output:
  Select galaxies removed from the empirical sample HDF5 file.
===================================================================================================================================================================================
"""

import h5py
import numpy as np

input_path = "/content/drive/MyDrive/SBI-NPE_IMF_Inference/Empirical data/integrated_spec_files/integrated_spectra_init.h5"
output_path = "/content/drive/MyDrive/SBI-NPE_IMF_Inference/Empirical data/integrated_spec_files/integrated_spectra_final.h5"

remove_ids = ['1-154031', '1-301561', '1-234285', '1-23189', '1-115398', '1-115354',
 '1-23866', '1-43497', '1-266298', '1-420770', '1-410718', '1-488469',
 '1-256860', '1-594316', '1-246928', '1-135506', '1-180522','1-113539',
 '1-604883', '1-456935', '1-456631', '1-456526', '1-402060', '1-457815',
 '1-149879', '1-295506', '1-178138', '1-42253', '1-230129', '1-321938',
 '1-321911', '1-456615', '1-442322']

with h5py.File(input_path, "r") as source:
    mangaids = source["mangaid"][:].astype(str)
    keep = ~np.isin(mangaids, remove_ids)
    with h5py.File(output_path, "w") as destination:
        for key in source.keys():
            data = source[key]
            if key == "wave_grid":
                destination.create_dataset(key, data=data[:])
            elif data.ndim > 0 and data.shape[0] == len(mangaids):
                destination.create_dataset(key, data=data[:][keep], compression="lzf")
            else:
                destination.create_dataset(key, data=data[:])

print("Filtered file created.")
print("Original galaxies:", len(mangaids))
print("Remaining galaxies:", np.sum(keep))
print("Removed galaxies:", np.sum(~keep))
