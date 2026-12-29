from radiomics import featureextractor
import torchio as tio
import SimpleITK as sitk
import os
import torch
from glob import glob
from tqdm import tqdm

class PyRadiomicsExtractor:
    def __init__(self):
        settings = {
            "resampledPixelSpacing": None,  # Do not resample
            "interpolator": "sitkBSpline",  # Irrelevant since no resampling
            "enableCExtensions": True,
        }

        self.extractor = featureextractor.RadiomicsFeatureExtractor(**settings)

        print("PyRadiomics initialized")

    def extract_features(self, img_path, seg_path) -> dict:

        img_tio = tio.ScalarImage(img_path)
        seg_tio = tio.LabelMap(seg_path)

        seg_tio = tio.Resample(target=img_tio)(seg_tio)        

        subject = tio.Subject(
            image=img_tio,
            label=seg_tio,
        )
        subject = tio.ToCanonical()(subject)
        subject = tio.Resample(target=(1, 1, 1))(subject)

        img_sitk = subject.image.as_sitk()
        seg_sitk = subject.label.as_sitk()

        # Float image avoids integer overflow in PyRadiomics' bin-edge computation
        img_sitk = sitk.Cast(img_sitk, sitk.sitkFloat32)

        # Robust binarization: every non-zero label -> 1
        seg_sitk = sitk.Cast(seg_sitk > 0, sitk.sitkUInt8)
        seg_sitk.CopyInformation(img_sitk)

        result = self.extractor.execute(img_sitk, seg_sitk)

        # Filter out diagnostic entries
        features_dict = {k: float(v) for k, v in result.items() if not k.startswith("diagnostics_")}

        # prepend radiomics_ to all feature names
        features_dict = {f"radiomics_{k}": v for k, v in features_dict.items()}

        # rename all columns which start with "radiomics_original_shape" into "shape_"
        features_dict = { (k.replace("radiomics_original_shape", "shape") if k.startswith("radiomics_original_shape") else k): v for k, v in features_dict.items() }

        # rename shape_VoxelVolume
        features_dict = { (k.replace("shape_VoxelVolume", "volume") if k.startswith("shape_VoxelVolume") else k): v for k, v in features_dict.items() }

        # remove shape_MeshVolume
        # features_dict = {k: v for k, v in features_dict.items() if k != "shape_MeshVolume"}

        return features_dict

def main(dataset):
    radiomics_extractor = PyRadiomicsExtractor()

    # get dataset name
    dataset_name = None
    if dataset is brain_data:
        dataset_name = "brain"
    elif dataset is breast_data:
        dataset_name = "breast"
    elif dataset is head_neck_data:
        dataset_name = "head_neck"
    elif dataset is liver_data:
        dataset_name = "liver"
    elif dataset is kidney_data:
        dataset_name = "kidney"
    elif dataset is sarcoma_data:
        dataset_name = "sarcoma"

    output_dir = f"/home/johannes/Data/SSD_1.9TB/VLM_ICL_GraphRAG/radiomics_classifier/features/{dataset_name}"
    os.makedirs(output_dir, exist_ok=True)

    for img_path, seg_path in tqdm(dataset):

        output_filepath = os.path.join(output_dir, f"{os.path.basename(img_path).replace('.nii.gz', '.pt')}")

        if os.path.exists(output_filepath):
            continue

        try:
            features = radiomics_extractor.extract_features(img_path, seg_path)
            # save features to output dir
            torch.save(features, output_filepath)
            
        except Exception as e:
            print(f"Failed to extract features for {img_path} and {seg_path}: {e}")
            continue        

if __name__ == "__main__":

    brain_img_paths = sorted(glob("/home/johannes/Data/SSD_1.9TB/VLM_ICL_GraphRAG/data/brain/MRI/*T1c*.nii.gz"))
    brain_seg_paths = sorted(glob("/home/johannes/Data/SSD_1.9TB/VLM_ICL_GraphRAG/data/brain/MRI/*merged.nii.gz"))
    assert len(brain_img_paths) == len(brain_seg_paths)
    brain_data = zip(brain_img_paths, brain_seg_paths)

    breast_img_paths = sorted(glob("/home/johannes/Data/SSD_1.9TB/VLM_ICL_GraphRAG/data/breast/MRI/*0001.nii.gz"))
    breast_seg_paths = sorted(glob("/home/johannes/Data/SSD_1.9TB/VLM_ICL_GraphRAG/data/breast/MRI/*segmentation.nii.gz"))
    assert len(breast_img_paths) == len(breast_seg_paths)
    breast_data = zip(breast_img_paths, breast_seg_paths)

    head_neck_img_paths = sorted(glob("/home/johannes/Data/SSD_1.9TB/VLM_ICL_GraphRAG/data/head-neck/CT/*ct.nii.gz"))
    head_neck_seg_paths = sorted(glob("/home/johannes/Data/SSD_1.9TB/VLM_ICL_GraphRAG/data/head-neck/CT/*mask.nii.gz"))
    assert len(head_neck_img_paths) == len(head_neck_seg_paths)
    head_neck_data = zip(head_neck_img_paths, head_neck_seg_paths)

    liver_img_paths = sorted(glob("/home/johannes/Data/SSD_1.9TB/VLM_ICL_GraphRAG/data/liver/CT/*ct_C2.nii.gz"))
    liver_seg_paths = sorted(glob("/home/johannes/Data/SSD_1.9TB/VLM_ICL_GraphRAG/data/liver/CT/*mask_C2.nii.gz"))
    assert len(liver_img_paths) == len(liver_seg_paths)
    liver_data = zip(liver_img_paths, liver_seg_paths)

    kidney_img_paths = sorted(glob("/home/johannes/Data/SSD_1.9TB/VLM_ICL_GraphRAG/data/kidney/CT/*arterial.nii.gz"))
    kidney_seg_paths = sorted(glob("/home/johannes/Data/SSD_1.9TB/VLM_ICL_GraphRAG/data/kidney/CT/*tumor.nii.gz"))
    assert len(kidney_img_paths) == len(kidney_seg_paths)
    kidney_data = zip(kidney_img_paths, kidney_seg_paths)

    sarcoma_img_paths = sorted(img for img in glob("/home/johannes/Data/SSD_1.9TB/VLM_ICL_GraphRAG/data/soft-tissue/MRI/*.nii.gz") if not "label" in img)
    sarcoma_seg_paths = sorted(img for img in glob("/home/johannes/Data/SSD_1.9TB/VLM_ICL_GraphRAG/data/soft-tissue/MRI/*.nii.gz") if "label" in img)
    assert len(sarcoma_img_paths) > 0
    assert len(sarcoma_img_paths) == len(sarcoma_seg_paths)
    sarcoma_data = zip(sarcoma_img_paths, sarcoma_seg_paths)

    datasets = [
        # brain_data,
        # breast_data,
        head_neck_data,
        # liver_data,
        # kidney_data,
        # sarcoma_data,
    ]

    for dataset in datasets:
        main(dataset)