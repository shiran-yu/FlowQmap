# (c) Mohammad Golbabaee 2024, University of Bristol
import numpy as np
import scipy.io as sio


def load_wm_gm_mask(q_ref=None, seg_maps_file=None, data='invivo'):
    """Load WM/GM segmentation masks, filtering T1/T2 outliers for in-vivo data."""
    if data == 'invivo':

        seg = sio.loadmat(seg_maps_file)['seg'].astype(np.uint8)

        mask_wm = (seg == 2) + (seg == 6) + (seg == 19) + (seg == 23)
        mask_wm = (mask_wm > 0)
        mask_cgm = (seg == 3) + (seg == 7) + (seg == 20) + (seg == 24)
        mask_cgm = (mask_cgm > 0)
        mask_gm = ((seg == 3) + (seg == 7) + (seg == 8)
                   + (seg == 9) + (seg == 10) + (seg == 11)
                   + (seg == 15) + (seg == 20) + (seg == 24)
                   + (seg == 25) + (seg == 26) + (seg == 27) + (seg == 28) + (seg == 29))
        mask_gm = (mask_gm > 0)

        mask = refine_mask_wmgm(q_ref, mask_wm, mask_gm, param={'pctl': [5, 99]})

        seg = seg * mask
        mask_wm = mask_wm & (mask > 0)
        mask_gm = mask_gm & (mask > 0)

    elif data == 'brainweb':
        seg = sio.loadmat(seg_maps_file)['seg'].astype(np.uint8)
        mask = (((seg == 2) + (seg == 3)) > 0).astype(np.uint8)  # GM+WM

        seg = seg * mask
        mask_wm = mask_gm = None

    return seg, mask, mask_wm, mask_gm


def refine_mask_wmgm(q_ref, mask_wm, mask_gm, param):
    """Filter WM/GM mask outliers by T1 (q_ref[0]) and T2 (q_ref[1]) bounds."""

    if 'pctl' in param:
        p_low, p_up = param['pctl']

        T1_up = np.percentile(q_ref[0, mask_gm], p_up)
        T2_up = np.percentile(q_ref[1, mask_gm], p_up)

        T1_low = np.percentile(q_ref[0, mask_wm], p_low)
        T2_low = np.percentile(q_ref[1, mask_wm], p_low)

    elif 'val' in param:
        T1_low, T2_low = param['val'][0]
        T1_up, T2_up = param['val'][1]

    mask_wmgm = (mask_wm + mask_gm) > 0
    q_ref_masked = q_ref * mask_wmgm[None, ...]

    within_T1 = (q_ref_masked[0] > T1_low) & (q_ref_masked[0] < T1_up)
    within_T2 = (q_ref_masked[1] > T2_low) & (q_ref_masked[1] < T2_up)
    mask_wmgm_refined = mask_wmgm & within_T1 & within_T2

    return mask_wmgm_refined.astype(np.uint8)


def basic_pd_mask(pd, thresh):
    from scipy.ndimage import binary_fill_holes
    """
    Gives a binary mask from 3D input proton density (PD).
    PD values lower than a threshold compared to PD's max (99th percentile) are masked out.

    Parameters:
    - pd: 3D numpy array (n1, n2, n3)
    - thresh: scalar threshold (between 0 and 1)

    Returns:
    - mask: 3D binary mask (n1, n2, n3)
    """
    pd = np.abs(pd)
    u = np.percentile(pd.ravel(), 99)

    pd = np.clip(pd, 0, u)
    pd = pd / u

    mask = np.zeros_like(pd, dtype=np.uint8)
    mask[pd > thresh] = 1

    mask = binary_fill_holes(mask, structure=np.ones((3, 3, 3))).astype(np.uint8)

    return mask > 0


def print_dictionary_selected_keys(dictionary, keys_to_print=["t1_mape", "t2_mape", "t1w_snr", "t2w_snr", "pdw_snr", "t1w_nrmse", "t2w_nrmse", "pdw_nrmse", "t1w_nrmse_range", "t2w_nrmse_range", "pdw_nrmse_range", "pd_nrmse", "t1w_nmae", "t2w_nmae", "pdw_nmae", "r1_nrmse", "r2_nrmse", "pd_psnr"]):
    for key in keys_to_print:
        if key in dictionary:
            print(f"{key}: {dictionary[key]:.4f}")


def complex_nrmse(im_ref, im):
    return np.linalg.norm(im - im_ref) / np.linalg.norm(im_ref)


def cos_dist(x_ref, x):
    """Return mean cosine (1 - |cos|) and sine distances across columns of [D, N]."""

    x_ref = x_ref.astype(np.cdouble)
    x = x.astype(np.cdouble)

    cos_simm = np.abs((np.conjugate(x) * x_ref).sum(axis=0)) / np.sqrt((np.abs(x) ** 2).sum(axis=0) * (np.abs(x_ref) ** 2).sum(axis=0))

    return 1 - cos_simm.mean(), (np.sqrt(1 - np.clip(cos_simm, 0.0, 1.0) ** 2)).mean()  # clip: rounding can push cos above 1


def evaluate_recon_compact_segnet_deli_v2(qmap, qmap0, mask_skulstrip,
                                          param=None, mr_signal=None, xm=None, xm_ref=None,
                                          mask_wm=None, mask_gm=None):
    """Compute T1/T2 and TSMI evaluation metrics."""
    out = {}

    mask_skulstrip = mask_skulstrip.astype(np.single)
    qmap = qmap.astype(np.single)
    qmap0 = qmap0.astype(np.single)

    t1 = qmap[0]
    t2 = qmap[1]
    pd = np.abs(qmap[2] + 1j * qmap[3])

    pd[np.isnan(pd)] = 0
    pd[np.isinf(pd)] = 0

    t2_ref = qmap0[1]
    t1_ref = qmap0[0]
    pd_ref = np.abs(qmap0[2] + 1j * qmap0[3])

    mask = (mask_skulstrip > 0)

    out['t1_mspe'] = np.mean(((t1[mask] - t1_ref[mask]) / t1_ref[mask]) ** 2)
    out['t2_mspe'] = np.mean(((t2[mask] - t2_ref[mask]) / t2_ref[mask]) ** 2)

    out['t1_mape'] = np.mean(np.abs(t1[mask] - t1_ref[mask]) / t1_ref[mask])
    out['t2_mape'] = np.mean(np.abs(t2[mask] - t2_ref[mask]) / t2_ref[mask])

    # T1/T2 are in seconds; report RMSE/MAE/bias in ms
    out['t1t2_mape'] = 0.5 * (out['t1_mape'] + out['t2_mape'])
    regions = {'': mask}
    if mask_wm is not None:
        regions['_wm'] = mask_wm
    if mask_gm is not None:
        regions['_gm'] = mask_gm
    for p_name, p, p_ref in (('t1', t1, t1_ref), ('t2', t2, t2_ref)):
        for suffix, region in regions.items():
            if region.sum() == 0:
                continue
            diff = p[region] - p_ref[region]
            out[f'{p_name}_rmse{suffix}_ms'] = 1e3 * np.sqrt(np.mean(diff ** 2))
            out[f'{p_name}_mae{suffix}_ms'] = 1e3 * np.mean(np.abs(diff))
            if suffix:
                out[f'{p_name}_mape{suffix}'] = np.mean(np.abs(diff) / p_ref[region])
                out[f'{p_name}_bias{suffix}_ms'] = 1e3 * np.mean(diff)

    if (xm_ref is not None) and (xm is not None):

        pd_mask = basic_pd_mask(pd_ref, 0.1)

        xm = xm.astype(np.csingle)
        xm_ref = xm_ref.astype(np.csingle)

        out['xm_cos_dist'], out['xm_cord_dist'] = cos_dist(xm_ref[:, mask], xm[:, mask])
        out['xm_cos_dist_pdmask'], out['xm_cord_dist_pdmask'], = cos_dist(xm_ref[:, pd_mask], xm[:, pd_mask])

        xm_norm = xm / np.linalg.norm(xm)
        xm_ref_norm = xm_ref / np.linalg.norm(xm_ref)

        out['xm_nrmse'] = complex_nrmse(xm_ref_norm[:, mask], xm_norm[:, mask])
        out['xm_nrmse_pdmask'] = complex_nrmse(xm_ref_norm[:, pd_mask], xm_norm[:, pd_mask])

        out['xm_nmse'] = out['xm_nrmse'] ** 2
        out['xm_nmse_pdmask'] = out['xm_nrmse_pdmask'] ** 2

        out['xm_ch_nrmse'] = sum(complex_nrmse(xm_ref_norm[i, mask], xm_norm[i, mask]) for i in range(5)) / 5
        out['xm_ch_nrmse_pdmask'] = sum(complex_nrmse(xm_ref_norm[i, pd_mask], xm_norm[i, pd_mask]) for i in range(5)) / 5

        out['xm_ch_nmse'] = sum(complex_nrmse(xm_ref_norm[i, mask], xm_norm[i, mask]) ** 2 for i in range(5)) / 5
        out['xm_ch_nmse_pdmask'] = sum(complex_nrmse(xm_ref_norm[i, pd_mask], xm_norm[i, pd_mask]) ** 2 for i in range(5)) / 5

    else:
        out['xm_nmse'] = out['xm_nmse_pdmask'] = out['xm_ch_nmse'] = out['xm_ch_nmse_pdmask'] = 0

    if (param is not None) and 'print_eval_metrics' in param:
        print_dictionary_selected_keys(out, keys_to_print=[
            "t1_mape", "t2_mape", "t1_mspe", "t2_mspe",
            "xm_cos_dist",
        ])

    return out
