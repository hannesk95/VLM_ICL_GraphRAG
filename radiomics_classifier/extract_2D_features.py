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

        # img_tio = tio.ScalarImage(img_path)
        # seg_tio = tio.LabelMap(seg_path)

        # seg_tio = tio.Resample(target=img_tio)(seg_tio)        

        # subject = tio.Subject(
        #     image=img_tio,
        #     label=seg_tio,
        # )
        # subject = tio.ToCanonical()(subject)
        # subject = tio.Resample(target=(1, 1, 1))(subject)

        # img_sitk = subject.image.as_sitk()
        # seg_sitk = subject.label.as_sitk()

        # # Float image avoids integer overflow in PyRadiomics' bin-edge computation
        # img_sitk = sitk.Cast(img_sitk, sitk.sitkFloat32)

        # # Robust binarization: every non-zero label -> 1
        # seg_sitk = sitk.Cast(seg_sitk > 0, sitk.sitkUInt8)
        # seg_sitk.CopyInformation(img_sitk)

        image = sitk.ReadImage(img_path, sitk.sitkFloat32)
        mask = sitk.ReadImage(seg_path, sitk.sitkUInt8)
        binary_mask = sitk.Cast(mask > 0, sitk.sitkUInt8)

        # PNGs may not carry consistent spatial metadata; make them match
        binary_mask.CopyInformation(image)

        result = self.extractor.execute(image, binary_mask)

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

def main(paths, dataset_name):

    img_paths, seg_paths = paths

    radiomics_extractor = PyRadiomicsExtractor()

    output_dir = f"/home/johannes/Data/SSD_1.9TB/VLM_ICL_GraphRAG/radiomics_classifier/features/{dataset_name}"
    os.makedirs(output_dir, exist_ok=True)

    len_dataset = int(len(img_paths) / 3)  # since we have 3 images per patient

    for i in range(len_dataset):
        img_paths_temp = img_paths[i*3:(i+1)*3]
        seg_paths_temp = seg_paths[i*3:(i+1)*3]

        if dataset_name != "breast":
            subject_id = os.path.basename(img_paths_temp[0]).split("_")[0]

        else:
            subject_id = os.path.basename(img_paths_temp[0]).split("_")[0] + "_" + os.path.basename(img_paths_temp[0]).split("_")[1]

        
        output_filepath = os.path.join(output_dir, f"{subject_id}_2Dfeatures.pt")

        feature_list = []
        for img_path, seg_path in zip(img_paths_temp, seg_paths_temp):

            try:
                features = radiomics_extractor.extract_features(img_path, seg_path)
                feature_list.append(features)
            except Exception as e:
                print(f"Failed to extract features for {img_path} and {seg_path}: {e}")
                continue 

        avg_features = {}
        for key in feature_list[0].keys():
            avg_features[key] = sum(d[key] for d in feature_list) / len(feature_list)
        
        torch.save(avg_features, output_filepath)



    



if __name__ == "__main__":

    brain_img_paths = sorted(img for img in glob("/home/johannes/Data/SSD_1.9TB/VLM_ICL_GraphRAG/runs/zero-shot_brain-T1c/cache/renders/*.png"))
    slice_identifier = [os.path.basename(img).split("_")[1] for img in brain_img_paths]
    # majority vote of slice_identifier
    majority_vote = max(set(slice_identifier), key=slice_identifier.count)
    brain_img_paths = sorted([img for img in brain_img_paths if os.path.basename(img).split("_")[1] == majority_vote])
    brain_seg_paths = [file.replace("renders", "renders/masks").replace(".png", "_mask.png") for file in brain_img_paths]
    assert len(brain_img_paths) == len(brain_seg_paths)

    breast_img_paths = sorted(img for img in glob("/home/johannes/Data/SSD_1.9TB/VLM_ICL_GraphRAG/runs/zero-shot_breast/cache/renders/*.png"))
    slice_identifier = [os.path.basename(img).split("_")[2] for img in breast_img_paths]
    # majority vote of slice_identifier
    majority_vote = max(set(slice_identifier), key=slice_identifier.count)
    breast_img_paths = sorted([img for img in breast_img_paths if os.path.basename(img).split("_")[2] == majority_vote])
    breast_seg_paths = [file.replace("renders", "renders/masks").replace(".png", "_mask.png") for file in breast_img_paths]
    assert len(breast_img_paths) == len(breast_seg_paths)

    head_neck_img_paths = sorted(img for img in glob("/home/johannes/Data/SSD_1.9TB/VLM_ICL_GraphRAG/runs/zero-shot_head-neck/cache/renders/*.png"))
    slice_identifier = [os.path.basename(img).split("_")[1] for img in head_neck_img_paths]
    # majority vote of slice_identifier
    majority_vote = max(set(slice_identifier), key=slice_identifier.count)
    head_neck_img_paths = sorted([img for img in head_neck_img_paths if os.path.basename(img).split("_")[1] == majority_vote])
    head_neck_seg_paths = [file.replace("renders", "renders/masks").replace(".png", "_mask.png") for file in head_neck_img_paths]
    assert len(head_neck_img_paths) == len(head_neck_seg_paths)

    liver_img_paths = sorted(img for img in glob("/home/johannes/Data/SSD_1.9TB/VLM_ICL_GraphRAG/runs/zero-shot_liver/cache/renders/*.png"))
    slice_identifier = [os.path.basename(img).split("_")[1] for img in liver_img_paths]
    # majority vote of slice_identifier
    majority_vote = max(set(slice_identifier), key=slice_identifier.count)
    liver_img_paths = sorted([img for img in liver_img_paths if os.path.basename(img).split("_")[1] == majority_vote])
    liver_seg_paths = [file.replace("renders", "renders/masks").replace(".png", "_mask.png") for file in liver_img_paths]
    assert len(liver_img_paths) == len(liver_seg_paths)

    kidney_img_paths = sorted(img for img in glob("/home/johannes/Data/SSD_1.9TB/VLM_ICL_GraphRAG/runs/zero-shot_kidney/cache/renders/*.png"))
    slice_identifier = [os.path.basename(img).split("_")[1] for img in kidney_img_paths]
    # majority vote of slice_identifier
    majority_vote = max(set(slice_identifier), key=slice_identifier.count)
    kidney_img_paths = sorted([img for img in kidney_img_paths if os.path.basename(img).split("_")[1] == majority_vote])
    kidney_seg_paths = [file.replace("renders", "renders/masks").replace(".png", "_mask.png") for file in kidney_img_paths]
    assert len(kidney_img_paths) == len(kidney_seg_paths)

    sarcoma_img_paths = sorted(img for img in glob("/home/johannes/Data/SSD_1.9TB/VLM_ICL_GraphRAG/runs/zero-shot_soft-tissue/cache/renders/*.png"))
    slice_identifier = [os.path.basename(img).split("_")[1] for img in sarcoma_img_paths]
    # majority vote of slice_identifier
    majority_vote = max(set(slice_identifier), key=slice_identifier.count)
    sarcoma_img_paths = sorted([img for img in sarcoma_img_paths if os.path.basename(img).split("_")[1] == majority_vote])
    sarcoma_seg_paths = [file.replace("renders", "renders/masks").replace(".png", "_mask.png") for file in sarcoma_img_paths]
    assert len(sarcoma_img_paths) == len(sarcoma_seg_paths)
    # sarcoma_data = zip(sarcoma_img_paths, sarcoma_seg_paths)

    # datasets = [
    #     # brain_data,
    #     # breast_data,
    #     # head_neck_data,
    #     # liver_data,
    #     # kidney_data,
    #     sarcoma_data,
    # ]

    datasets = {
        "brain": [brain_img_paths, brain_seg_paths],
        # "breast": [breast_img_paths, breast_seg_paths],
        # "head-neck": [head_neck_img_paths, head_neck_seg_paths],
        # "liver": [liver_img_paths, liver_seg_paths],
        # "kidney": [kidney_img_paths, kidney_seg_paths],
        # "soft-tissue": [sarcoma_img_paths, sarcoma_seg_paths]
        }

    for dataset_key in datasets.keys():
        main(datasets[dataset_key], dataset_key)