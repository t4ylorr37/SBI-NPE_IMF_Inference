import h5py
import matplotlib.pyplot as plt
import numpy as np

with h5py.File('/content/drive/MyDrive/SBI-NPE_IMF_Inference/Simulation data/Stage 0/old_stage_0_sims.h5', 'r') as f:
    sim_ids = f["sim_id"].asstr()[()]
    spectra = f["spectra"][()]
    theta = f["theta"][()]
    wave_grid = f["wave_grid"][()]

    def EW_indices(sspectra, wave_grid):
        # TiO0.89
        bhigh, blow = 8855, 8835
        rhigh, rlow = 8890, 8870
        blueinterv = (wave_grid >= blow) & (wave_grid <= bhigh)
        redinterv = (wave_grid >= rlow) & (wave_grid <= rhigh)
        flux_blue = np.mean(sspectra[:,blueinterv], axis=1)
        flux_red = np.mean(sspectra[:,redinterv], axis=1)
        TiO_flux_ratio = flux_blue / flux_red

        #FeI0.50
        fe_bluelow, fe_bluehigh = 4947.9, 4979.2
        fe_redlow, fe_redhigh = 5055.4, 5066.7
        fe_ftlow, fe_fthigh = 4979.2, 5055.4
        fe_redinterv = (wave_grid >= fe_redlow) & (wave_grid <= fe_redhigh)
        fe_blueinterv = (wave_grid >= fe_bluelow) & (wave_grid <= fe_bluehigh)
        fe_flux_blue = np.mean(sspectra[:,fe_blueinterv], axis=1)
        fe_flux_red = np.mean(sspectra[:,fe_redinterv], axis=1)
        fe_wave_blue = np.mean(wave_grid[fe_blueinterv])
        fe_wave_red = np.mean(wave_grid[fe_redinterv])
        fe_ftband = (wave_grid >= fe_ftlow) & (wave_grid <= fe_fthigh)
        fe_w, fe_f = wave_grid[fe_ftband], sspectra[:,fe_ftband]
        cont_slope = (fe_flux_blue - fe_flux_red) / (fe_wave_blue - fe_wave_red)
        cont = fe_flux_blue[:, None] + cont_slope[:, None] * (fe_w[None, :] - fe_wave_blue)
        fe_index = np.trapezoid(1 - fe_f / cont, fe_w, axis=1) # 1 EW per spectrum in angstroms

        #NaI0.82
        na_bluelow, na_bluehigh = 8170, 8177
        na_redlow, na_redhigh = 8205, 8215
        na_ftlow, na_fthigh = 8177, 8205
        na_redinterv = (wave_grid >= na_redlow) & (wave_grid <= na_redhigh)
        na_blueinterv = (wave_grid >= na_bluelow) & (wave_grid <= na_bluehigh)
        na_flux_blue = np.mean(sspectra[:,na_blueinterv], axis=1)
        na_flux_red = np.mean(sspectra[:,na_redinterv], axis=1)
        na_wave_blue = np.mean(wave_grid[na_blueinterv])
        na_wave_red = np.mean(wave_grid[na_redinterv])
        na_ftband = (wave_grid >= na_ftlow) & (wave_grid <= na_fthigh)
        na_w, na_f = wave_grid[na_ftband], sspectra[:,na_ftband]
        cont_slope = (na_flux_blue - na_flux_red) / (na_wave_blue - na_wave_red)
        cont = na_flux_blue[:, None] + cont_slope[:, None] * (na_w[None, :] - na_wave_blue)
        na_index = np.trapezoid(1 - na_f / cont, na_w, axis=1) # 1 EW per spectrum in angstroms

        # CaII0.86
        ca1_bluelow, ca1_bluehigh = 8474, 8484
        ca1_redlow, ca1_redhigh = 8563, 8577
        ca1_ftlow, ca1_fthigh = 8484, 8513
        ca1_redinterv = (wave_grid >= ca1_redlow) & (wave_grid <= ca1_redhigh)
        ca1_blueinterv = (wave_grid >= ca1_bluelow) & (wave_grid <= ca1_bluehigh)
        ca1_flux_blue = np.mean(sspectra[:,ca1_blueinterv], axis=1)
        ca1_flux_red = np.mean(sspectra[:,ca1_redinterv], axis=1)
        ca1_wave_blue = np.mean(wave_grid[ca1_blueinterv])
        ca1_wave_red = np.mean(wave_grid[ca1_redinterv])
        ca1_ftband = (wave_grid >= ca1_ftlow) & (wave_grid <= ca1_fthigh)
        ca1_w, ca1_f = wave_grid[ca1_ftband], sspectra[:,ca1_ftband]
        cont_slope = (ca1_flux_blue - ca1_flux_red) / (ca1_wave_blue - ca1_wave_red)
        cont = ca1_flux_blue[:, None] + cont_slope[:, None] * (ca1_w[None, :] - ca1_wave_blue)
        ca1_index = np.trapezoid(1 - ca1_f / cont, ca1_w, axis=1) # 1 EW per spectrum in angstroms

        ca2_bluelow, ca2_bluehigh = 8474, 8484
        ca2_redlow, ca2_redhigh = 8565, 8577
        ca2_ftlow, ca2_fthigh = 8522, 8562
        ca2_redinterv = (wave_grid >= ca2_redlow) & (wave_grid <= ca2_redhigh)
        ca2_blueinterv = (wave_grid >= ca2_bluelow) & (wave_grid <= ca2_bluehigh)
        ca2_flux_blue = np.mean(sspectra[:,ca2_blueinterv], axis=1)
        ca2_flux_red = np.mean(sspectra[:,ca2_redinterv], axis=1)
        ca2_wave_blue = np.mean(wave_grid[ca2_blueinterv])
        ca2_wave_red = np.mean(wave_grid[ca2_redinterv])
        ca2_ftband = (wave_grid >= ca2_ftlow) & (wave_grid <= ca2_fthigh)
        ca2_w, ca2_f = wave_grid[ca2_ftband], sspectra[:,ca2_ftband]
        cont_slope = (ca2_flux_blue - ca2_flux_red) / (ca2_wave_blue - ca2_wave_red)
        cont = ca2_flux_blue[:, None] + cont_slope[:, None] * (ca2_w[None, :] - ca2_wave_blue)
        ca2_index = np.trapezoid(1 - ca2_f / cont, ca2_w, axis=1) # 1 EW per spectrum in angstroms

        ca3_bluelow, ca3_bluehigh = 8619, 8642
        ca3_redlow, ca3_redhigh = 8700, 8725
        ca3_ftlow, ca3_fthigh = 8642, 8682
        ca3_redinterv = (wave_grid >= ca3_redlow) & (wave_grid <= ca3_redhigh)
        ca3_blueinterv = (wave_grid >= ca3_bluelow) & (wave_grid <= ca3_bluehigh)
        ca3_flux_blue = np.mean(sspectra[:,ca3_blueinterv], axis=1)
        ca3_flux_red = np.mean(sspectra[:,ca3_redinterv], axis=1)
        ca3_wave_blue = np.mean(wave_grid[ca3_blueinterv])
        ca3_wave_red = np.mean(wave_grid[ca3_redinterv])
        ca3_ftband = (wave_grid >= ca3_ftlow) & (wave_grid <= ca3_fthigh)
        ca3_w, ca3_f = wave_grid[ca3_ftband], sspectra[:,ca3_ftband]
        cont_slope = (ca3_flux_blue - ca3_flux_red) / (ca3_wave_blue - ca3_wave_red)
        cont = ca3_flux_blue[:, None] + cont_slope[:, None] * (ca3_w[None, :] - ca3_wave_blue)
        ca3_index = np.trapezoid(1 - ca3_f / cont, ca3_w, axis=1) # 1 EW per spectrum in angstroms

        return TiO_flux_ratio, fe_index, na_index, ca1_index, ca2_index, ca3_index

    sims = []
    TiO = []
    na = []
    fe = []
    ca1 = []
    ca2 = []
    ca3 = []

    for sim in range(len(sim_ids)):
        TiO_flux_ratio, fe_index, na_index, ca1_index, ca2_index, ca3_index = EW_indices(spectra, wave_grid)
        sims.append(sim_ids[sim])
        TiO.append(TiO_flux_ratio)
        fe.append(fe_index)
        na.append(na_index)
        ca1.append(ca1_index)
        ca2.append(ca2_index)
        ca3.append(ca3_index)

    out_folder = "/content/drive/MyDrive/SBI-NPE_IMF_Inference/Simulation data/Old_galaxies_EW_indices.txt"
    header = "sim id  FeI0.50  NaII0.82 Doublet   CaII0.86 Triplet 1  CaII0.86 Triplet 2  CaII0.86 Triplet 3  TiO0.89"
    np.savetxt(out_folder, np.column_stack([sims, fe, na, ca1, ca2, ca3, TiO]), fmt="%s", header=header)

with h5py.File('/content/drive/MyDrive/SBI-NPE_IMF_Inference/Simulation data/Stage 0/young_stage_0_sims.h5', 'r') as f:
    sim_ids = f["sim_id"].asstr()[()]
    spectra = f["spectra"][()]
    theta = f["theta"][()]
    wave_grid = f["wave_grid"][()]

    def EW_indices(sspectra, wave_grid):
        # TiO0.89
        bhigh, blow = 8855, 8835
        rhigh, rlow = 8890, 8870
        blueinterv = (wave_grid >= blow) & (wave_grid <= bhigh)
        redinterv = (wave_grid >= rlow) & (wave_grid <= rhigh)
        flux_blue = np.mean(sspectra[:,blueinterv], axis=1)
        flux_red = np.mean(sspectra[:,redinterv], axis=1)
        TiO_flux_ratio = flux_blue / flux_red

        #FeI0.50
        fe_bluelow, fe_bluehigh = 4947.9, 4979.2
        fe_redlow, fe_redhigh = 5055.4, 5066.7
        fe_ftlow, fe_fthigh = 4979.2, 5055.4
        fe_redinterv = (wave_grid >= fe_redlow) & (wave_grid <= fe_redhigh)
        fe_blueinterv = (wave_grid >= fe_bluelow) & (wave_grid <= fe_bluehigh)
        fe_flux_blue = np.mean(sspectra[:,fe_blueinterv], axis=1)
        fe_flux_red = np.mean(sspectra[:,fe_redinterv], axis=1)
        fe_wave_blue = np.mean(wave_grid[fe_blueinterv])
        fe_wave_red = np.mean(wave_grid[fe_redinterv])
        fe_ftband = (wave_grid >= fe_ftlow) & (wave_grid <= fe_fthigh)
        fe_w, fe_f = wave_grid[fe_ftband], sspectra[:,fe_ftband]
        cont_slope = (fe_flux_blue - fe_flux_red) / (fe_wave_blue - fe_wave_red)
        cont = fe_flux_blue[:, None] + cont_slope[:, None] * (fe_w[None, :] - fe_wave_blue)
        fe_index = np.trapezoid(1 - fe_f / cont, fe_w, axis=1) # 1 EW per spectrum in angstroms

        #NaI0.82
        na_bluelow, na_bluehigh = 8170, 8177
        na_redlow, na_redhigh = 8205, 8215
        na_ftlow, na_fthigh = 8177, 8205
        na_redinterv = (wave_grid >= na_redlow) & (wave_grid <= na_redhigh)
        na_blueinterv = (wave_grid >= na_bluelow) & (wave_grid <= na_bluehigh)
        na_flux_blue = np.mean(sspectra[:,na_blueinterv], axis=1)
        na_flux_red = np.mean(sspectra[:,na_redinterv], axis=1)
        na_wave_blue = np.mean(wave_grid[na_blueinterv])
        na_wave_red = np.mean(wave_grid[na_redinterv])
        na_ftband = (wave_grid >= na_ftlow) & (wave_grid <= na_fthigh)
        na_w, na_f = wave_grid[na_ftband], sspectra[:,na_ftband]
        cont_slope = (na_flux_blue - na_flux_red) / (na_wave_blue - na_wave_red)
        cont = na_flux_blue[:, None] + cont_slope[:, None] * (na_w[None, :] - na_wave_blue)
        na_index = np.trapezoid(1 - na_f / cont, na_w, axis=1) # 1 EW per spectrum in angstroms

        # CaII0.86
        ca1_bluelow, ca1_bluehigh = 8474, 8484
        ca1_redlow, ca1_redhigh = 8563, 8577
        ca1_ftlow, ca1_fthigh = 8484, 8513
        ca1_redinterv = (wave_grid >= ca1_redlow) & (wave_grid <= ca1_redhigh)
        ca1_blueinterv = (wave_grid >= ca1_bluelow) & (wave_grid <= ca1_bluehigh)
        ca1_flux_blue = np.mean(sspectra[:,ca1_blueinterv], axis=1)
        ca1_flux_red = np.mean(sspectra[:,ca1_redinterv], axis=1)
        ca1_wave_blue = np.mean(wave_grid[ca1_blueinterv])
        ca1_wave_red = np.mean(wave_grid[ca1_redinterv])
        ca1_ftband = (wave_grid >= ca1_ftlow) & (wave_grid <= ca1_fthigh)
        ca1_w, ca1_f = wave_grid[ca1_ftband], sspectra[:,ca1_ftband]
        cont_slope = (ca1_flux_blue - ca1_flux_red) / (ca1_wave_blue - ca1_wave_red)
        cont = ca1_flux_blue[:, None] + cont_slope[:, None] * (ca1_w[None, :] - ca1_wave_blue)
        ca1_index = np.trapezoid(1 - ca1_f / cont, ca1_w, axis=1) # 1 EW per spectrum in angstroms

        ca2_bluelow, ca2_bluehigh = 8474, 8484
        ca2_redlow, ca2_redhigh = 8565, 8577
        ca2_ftlow, ca2_fthigh = 8522, 8562
        ca2_redinterv = (wave_grid >= ca2_redlow) & (wave_grid <= ca2_redhigh)
        ca2_blueinterv = (wave_grid >= ca2_bluelow) & (wave_grid <= ca2_bluehigh)
        ca2_flux_blue = np.mean(sspectra[:,ca2_blueinterv], axis=1)
        ca2_flux_red = np.mean(sspectra[:,ca2_redinterv], axis=1)
        ca2_wave_blue = np.mean(wave_grid[ca2_blueinterv])
        ca2_wave_red = np.mean(wave_grid[ca2_redinterv])
        ca2_ftband = (wave_grid >= ca2_ftlow) & (wave_grid <= ca2_fthigh)
        ca2_w, ca2_f = wave_grid[ca2_ftband], sspectra[:,ca2_ftband]
        cont_slope = (ca2_flux_blue - ca2_flux_red) / (ca2_wave_blue - ca2_wave_red)
        cont = ca2_flux_blue[:, None] + cont_slope[:, None] * (ca2_w[None, :] - ca2_wave_blue)
        ca2_index = np.trapezoid(1 - ca2_f / cont, ca2_w, axis=1) # 1 EW per spectrum in angstroms

        ca3_bluelow, ca3_bluehigh = 8619, 8642
        ca3_redlow, ca3_redhigh = 8700, 8725
        ca3_ftlow, ca3_fthigh = 8642, 8682
        ca3_redinterv = (wave_grid >= ca3_redlow) & (wave_grid <= ca3_redhigh)
        ca3_blueinterv = (wave_grid >= ca3_bluelow) & (wave_grid <= ca3_bluehigh)
        ca3_flux_blue = np.mean(sspectra[:,ca3_blueinterv], axis=1)
        ca3_flux_red = np.mean(sspectra[:,ca3_redinterv], axis=1)
        ca3_wave_blue = np.mean(wave_grid[ca3_blueinterv])
        ca3_wave_red = np.mean(wave_grid[ca3_redinterv])
        ca3_ftband = (wave_grid >= ca3_ftlow) & (wave_grid <= ca3_fthigh)
        ca3_w, ca3_f = wave_grid[ca3_ftband], sspectra[:,ca3_ftband]
        cont_slope = (ca3_flux_blue - ca3_flux_red) / (ca3_wave_blue - ca3_wave_red)
        cont = ca3_flux_blue[:, None] + cont_slope[:, None] * (ca3_w[None, :] - ca3_wave_blue)
        ca3_index = np.trapezoid(1 - ca3_f / cont, ca3_w, axis=1) # 1 EW per spectrum in angstroms

        return TiO_flux_ratio, fe_index, na_index, ca1_index, ca2_index, ca3_index

    sims = []
    TiO = []
    na = []
    fe = []
    ca1 = []
    ca2 = []
    ca3 = []

    for sim in range(len(sim_ids)):
        TiO_flux_ratio, fe_index, na_index, ca1_index, ca2_index, ca3_index = EW_indices(spectra, wave_grid)
        sims.append(sim_ids[sim])
        TiO.append(TiO_flux_ratio)
        fe.append(fe_index)
        na.append(na_index)
        ca1.append(ca1_index)
        ca2.append(ca2_index)
        ca3.append(ca3_index)

    out_folder = "/content/drive/MyDrive/SBI-NPE_IMF_Inference/Simulation data/Young_galaxies_EW_indices.txt"
    header = "sim id  FeI0.50  NaII0.82 Doublet   CaII0.86 Triplet 1  CaII0.86 Triplet 2  CaII0.86 Triplet 3  TiO0.89"
    np.savetxt(out_folder, np.column_stack([sims, fe, na, ca1, ca2, ca3, TiO]), fmt="%s", header=header)