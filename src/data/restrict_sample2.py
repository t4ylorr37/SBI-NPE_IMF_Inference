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

input_path = "/content/drive/MyDrive/SBI-NPE_IMF_Inference/Empirical data/integrated_spec_files/integrated_spectra_final.h5"
output_path = "/content/drive/MyDrive/SBI-NPE_IMF_Inference/Empirical data/integrated_spec_files/integrated_spectra_final_2.h5"

remove_ids = ['1-77735', '1-606221', '1-24056', '1-195355', '1-82687', '1-113375',
 '1-36833', '1-37695', '1-584473', '1-377378', '1-378182', '1-121206',
 '1-43679', '1-152389', '1-152474', '1-152563', '1-37167', '1-460461',
 '1-217326', '1-138105', '1-277154', '1-277159', '1-494684', '1-523027',
 '1-147815', '1-93257', '1-178856', '1-31801', '1-44745', '1-456973',
 '1-201307', '1-587930', '1-420908', '1-420901', '1-174966', '1-187394',
 '1-272055', '1-268986', '1-45593', '1-384100', '1-230291', '1-322277']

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
