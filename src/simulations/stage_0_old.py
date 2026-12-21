import fsps
import h5py
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

out_path = 

sp = fsps.StellarPopulation(zcontinuous=1, add_neb_emission=True, add_neb_continuum=True, zred=0.0, imf_type=2, imf_upper_limit=300.0)
sp.params["logzsol"] = 0.362
sp.params["imf1"] =
sp.params["imf2"] = 2.3
sp.params["imf3"] =
sp.params["gas_logu"] = 
sp.params["gas_logz"] =
sp.params["sfh"] =
sp.params["tau"] =
sp.params["tage"] =
sp.params["dust_type"] =
sp.params["dust1"] =
sp.params["dust2"] =

fsps.StellarPopulation.compute_csp()