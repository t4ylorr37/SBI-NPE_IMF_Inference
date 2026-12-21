import fsps
import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sp = fsps.StellarPopulation(zcontinuous=1, add_neb_emission=True, add_neb_continuum=True, zred=0.0, imf_type=2, imf_upper_limit=300.0)

logzsol