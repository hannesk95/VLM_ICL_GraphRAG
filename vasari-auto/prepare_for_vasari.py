"""Register a BraTS-space case to MNI152 1mm so VASARI-auto can use its atlases."""
from pathlib import Path
import ants
import numpy as np


def register_seg_to_mni(t1_file, seg_file, atlases, out_dir, transform="Affine",
                        enhancing_label=None):
    """Return (seg_mni_path, t1_mni_path).

    t1_file         skull-stripped T1 or T1CE on the same grid as seg_file
    transform       "Affine" keeps tissue proportions; "SyN" fits anatomy more
                    closely but can locally distort lesion volumes
    enhancing_label value of enhancing tumour in seg_file; it is recoded to 3.
                    None = detect (4 in BraTS up to 2021, 3 from 2023)
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    fixed = ants.image_read(str(Path(atlases) / "MNI152_T1_1mm_brain.nii.gz"))
    t1 = ants.image_read(str(t1_file))
    seg = ants.image_read(str(seg_file))
    if t1.shape != seg.shape or not np.allclose(t1.origin, seg.origin, atol=1e-2):
        raise ValueError("T1 and segmentation are not on the same grid")

    arr = np.rint(seg.numpy()).astype("uint8")
    labels = set(np.unique(arr)) - {0}
    if enhancing_label is None:
        enhancing_label = 4 if 4 in labels else 3
    if not labels <= {1, 2, enhancing_label}:
        raise ValueError(f"Unexpected labels {sorted(map(int, labels))}")
    arr[arr == enhancing_label] = 3
    seg = seg.new_image_like(arr.astype("float32"))

    reg = ants.registration(fixed=fixed, moving=t1, type_of_transform=transform)
    seg_mni = ants.apply_transforms(fixed, seg, reg["fwdtransforms"],
                                    interpolator="nearestNeighbor")
    seg_mni = seg_mni.clone("unsigned char")

    seg_out = out_dir / "segmentation_mni.nii.gz"
    t1_out = out_dir / "t1_mni.nii.gz"
    ants.image_write(seg_mni, str(seg_out))
    ants.image_write(reg["warpedmovout"], str(t1_out))
    return str(seg_out), str(t1_out)
