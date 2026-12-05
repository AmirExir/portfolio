"""AEGLab AC defaults parallel the fingerprinted transmission benchmark without loading PyTorch."""

SOLVER = dict(algorithm="nr", init="dc", max_iteration=50, tolerance_mva=1e-8, numba=False,
              enforce_q_lims=True, check_connectivity=True, calculate_voltage_angles=True, run_control=False)
