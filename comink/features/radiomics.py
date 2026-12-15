import numpy as np


def extract_radiomics_patient(img, masks, spacing, channels, cfg):
    import SimpleITK as sitk
    from radiomics import featureextractor

    ext = featureextractor.RadiomicsFeatureExtractor(
        binWidth=cfg["bin_width"],
        resampledPixelSpacing=None,
        normalize=False,
        correctMask=True,
    )
    ext.disableAllFeatures()
    ext.disableAllImageTypes()
    ext.enableImageTypeByName("Original")
    for name in cfg["feature_classes"]:
        ext.enableFeatureClassByName(name)

    feats = {}
    sp = (float(spacing),) * 3
    for c, ch in enumerate(channels):
        m = masks[c] if masks.ndim == 4 else masks
        img_itk = sitk.GetImageFromArray(np.asarray(img[c], dtype=np.float32))
        msk_itk = sitk.GetImageFromArray(np.asarray(m, dtype=np.uint8))
        img_itk.SetSpacing(sp)
        msk_itk.SetSpacing(sp)
        for key, val in ext.execute(img_itk, msk_itk, label=1).items():
            if key.startswith("diagnostics"):
                continue
            try:
                val = float(val)
            except (TypeError, ValueError):
                continue
            if np.isfinite(val):
                feats[f"{ch}_{key}"] = val
    return feats
