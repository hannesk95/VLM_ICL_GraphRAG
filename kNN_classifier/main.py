import os
import torch
import pandas as pd
import numpy as np
from glob import glob
from PIL import Image
from collections import Counter
from transformers import AutoProcessor, AutoImageProcessor, AutoModel
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, matthews_corrcoef

class Embedder:
    def __init__(self, model_name = None):

        assert model_name is not None, "Model name must be provided"
        assert model_name in ["google/medsiglip-448", "facebook/dinov3-vits16-pretrain-lvd1689m"], "Unsupported model name"

        self.model_name = model_name

        if model_name == "google/medsiglip-448":
            self.model = AutoModel.from_pretrained(model_name).to("cuda")
            self.processor = AutoProcessor.from_pretrained(model_name)
        
        if model_name == "facebook/dinov3-vits16-pretrain-lvd1689m":
            self.model = AutoModel.from_pretrained(model_name).to("cuda")
            self.processor = AutoImageProcessor.from_pretrained(model_name)

    def _l2(self, x: np.ndarray) -> np.ndarray:
        return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-8)

    def __call__(self, img_path):

        if self.model_name == "google/medsiglip-448":

            image = Image.open(img_path).convert("RGB")
            inputs = self.processor(images=image, return_tensors="pt")["pixel_values"].to(self.model.device)
            
            with torch.inference_mode():
                outputs = self.model.get_image_features(pixel_values=inputs)

            return outputs.pooler_output[0].detach().cpu()
            
            # e = e.detach()[0]
            # return self._l2(e.detach().cpu().numpy())

        if self.model_name == "facebook/dinov3-vits16-pretrain-lvd1689m":
            
            image = Image.open(img_path).convert("RGB")
            inputs = self.processor(images=image, return_tensors="pt").to(self.model.device)
            
            with torch.inference_mode():
                outputs = self.model(**inputs)

            return outputs.pooler_output[0].detach().cpu()
            
            # pooled_output = outputs.pooler_output[0]
            # return pooled_output



def main(dataset, embedder_model):

    uids = [path.split("/")[-1].split('_')[-2] for path in glob(f"/home/johannes/Data/SSD_1.9TB/VLM_ICL_GraphRAG/runs/zero-shot_{dataset}*/cache/renders/*.png")]
    # get uids which occors most often    
    most_common_uid = Counter(uids).most_common(1)[0][0]

    files = sorted(glob(f"/home/johannes/Data/SSD_1.9TB/VLM_ICL_GraphRAG/runs/zero-shot_{dataset}*/cache/renders/*{most_common_uid}*.png"))

    if "brain" in dataset:
            pid = [os.path.basename(path).split('_')[0] for path in files]
    elif dataset == "breast":
        pid = ["DUKE_" + os.path.basename(path).split('_')[1] for path in files]    
    elif dataset == "head-neck":
        pid = [os.path.basename(path).split('_')[0] for path in files]
    elif dataset == "kidney":
        pid = [os.path.basename(path).split('_')[0] for path in files]
    elif dataset == "liver":
        pid = [os.path.basename(path).split('_')[0] for path in files]
    elif dataset == "soft-tissue":
        pid = [os.path.basename(path).split('_')[0] for path in files]
    else:
        raise ValueError(f"Unknown dataset {dataset}")

    embedder = Embedder(model_name=embedder_model)
    embeddings = [embedder(file) for file in files]

    df = pd.DataFrame({
        "pid": pid,
        "embedding": embeddings
    })

    # average by pid
    averaged_by_pid = df.groupby("pid")["embedding"].apply(lambda x: torch.mean(torch.stack(x.tolist()), dim=0))

    bacc_scores_k3 = []
    bacc_scores_k5 = []
    bacc_scores_k10 = []
    roc_auc_scores_k3 = []
    roc_auc_scores_k5 = []
    roc_auc_scores_k10 = []
    mcc_scores_k3 = []
    mcc_scores_k5 = []
    mcc_scores_k10 = []

    for fold in range(5):
        df = pd.read_csv(glob(f"/home/johannes/Data/SSD_1.9TB/VLM_ICL_GraphRAG/runs/zero-shot_{dataset}*/fold{fold}/index.csv")[0])
        # merge with averaged embeddings by pid
        df = df.merge(averaged_by_pid, on="pid", how="left")

        # fit kNN classifier on column split "train"
        train_df = df[df["split"] == "train"]
        test_df = df[df["split"] == "test"]

        X_train = torch.stack(train_df["embedding"].tolist()).numpy()
        y_train = train_df["y"].values
        X_test = torch.stack(test_df["embedding"].tolist()).numpy()
        y_test = test_df["y"].values

        for k in [3, 5, 10]:

            knn = KNeighborsClassifier(n_neighbors=k, metric="cosine")
            knn.fit(X_train, y_train)
            y_pred = knn.predict(X_test)
            y_prob = knn.predict_proba(X_test)[:, 1]
            bal_acc = balanced_accuracy_score(y_test, y_pred)
            roc_auc = roc_auc_score(y_test, y_prob)
            mcc = matthews_corrcoef(y_test, y_pred)
            if k == 3:
                bacc_scores_k3.append(bal_acc)
                roc_auc_scores_k3.append(roc_auc)
                mcc_scores_k3.append(mcc)
            elif k == 5:
                bacc_scores_k5.append(bal_acc)
                roc_auc_scores_k5.append(roc_auc)
                mcc_scores_k5.append(mcc)
            elif k == 10:
                bacc_scores_k10.append(bal_acc)
                roc_auc_scores_k10.append(roc_auc)
                mcc_scores_k10.append(mcc)

    print(f"\nDataset {dataset} average balanced accuracy k3 : {np.mean(bacc_scores_k3):.4f}, average ROC AUC k3 : {np.mean(roc_auc_scores_k3):.4f}, average MCC k3: {np.mean(mcc_scores_k3):.4f}")
    print(f"Dataset {dataset} average balanced accuracy k5 : {np.mean(bacc_scores_k5):.4f}, average ROC AUC k5 : {np.mean(roc_auc_scores_k5):.4f}, average MCC k5: {np.mean(mcc_scores_k5):.4f}")
    print(f"Dataset {dataset} average balanced accuracy k10 : {np.mean(bacc_scores_k10):.4f}, average ROC AUC k10 : {np.mean(roc_auc_scores_k10):.4f}, average MCC k10: {np.mean(mcc_scores_k10):.4f}\n")

    # store results in ./results/ directory
    # create directory if it does not exist
    os.makedirs("./results/", exist_ok=True)
    results_df = pd.DataFrame({
        "dataset": [dataset],
        "bacc_k3": [np.mean(bacc_scores_k3)],
        "roc_auc_k3": [np.mean(roc_auc_scores_k3)],
        "mcc_k3": [np.mean(mcc_scores_k3)],
        "bacc_k5": [np.mean(bacc_scores_k5)],
        "roc_auc_k5": [np.mean(roc_auc_scores_k5)],
        "mcc_k5": [np.mean(mcc_scores_k5)],
        "bacc_k10": [np.mean(bacc_scores_k10)],
        "roc_auc_k10": [np.mean(roc_auc_scores_k10)],
        "mcc_k10": [np.mean(mcc_scores_k10)],
    })
    results_df.to_csv(f"./results/{dataset}_results_{embedder_model.replace('/', '_')}.csv", index=False) 

if __name__ == "__main__":

    for embedder_model in [
        "google/medsiglip-448", 
        "facebook/dinov3-vits16-pretrain-lvd1689m"
        ]:
        
        for dataset in [
            "brain",
            "breast", 
            "head-neck", 
            "kidney", 
            "liver", 
            "soft-tissue"
            ]:
            
            main(dataset, embedder_model)
