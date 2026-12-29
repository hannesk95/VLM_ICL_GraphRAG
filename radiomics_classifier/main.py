# manual nested cross-validation for random forest on a classification dataset
import pandas as pd
import numpy as np
import torch
from numpy import mean
from numpy import std
from glob import glob
from sklearn.datasets import make_classification
from sklearn.model_selection import StratifiedKFold
from sklearn.model_selection import GridSearchCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, roc_auc_score, matthews_corrcoef
from sklearn.pipeline import Pipeline
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier

def main(dataset, dim):

    bacc_list = []
    roc_auc_list = []
    mcc_list = []

    for fold in range(5):
        df = pd.read_csv(glob(f"/home/johannes/Data/SSD_1.9TB/VLM_ICL_GraphRAG/runs/zero-shot_{dataset}*/fold{fold}/index.csv")[0])

        train_ids = df[df['split'] == 'train']['pid'].tolist()
        train_labels = df[df['split'] == 'train']['y'].tolist()
        val_ids = df[df['split'] == 'val']['pid'].tolist()
        val_labels = df[df['split'] == 'val']['y'].tolist()
        test_ids = df[df['split'] == 'test']['pid'].tolist()
        test_labels = df[df['split'] == 'test']['y'].tolist()

        train_files = []
        for train_id in train_ids:
                if dim == "2D":
                    train_files.append(glob(f"/home/johannes/Data/SSD_1.9TB/VLM_ICL_GraphRAG/radiomics_classifier/features/{dataset}/{train_id}*_2Dfeatures.pt")[0])
                elif dim == "3D":
                    train_files.extend(glob(f"/home/johannes/Data/SSD_1.9TB/VLM_ICL_GraphRAG/radiomics_classifier/features/{dataset}/{train_id}*.pt"))
                    train_files = [file for file in train_files if not "2Dfeatures" in file]
        val_files = []
        for val_id in val_ids:
                if dim == "2D":
                    val_files.append(glob(f"/home/johannes/Data/SSD_1.9TB/VLM_ICL_GraphRAG/radiomics_classifier/features/{dataset}/{val_id}*_2Dfeatures.pt")[0])
                elif dim == "3D":
                    val_files.extend(glob(f"/home/johannes/Data/SSD_1.9TB/VLM_ICL_GraphRAG/radiomics_classifier/features/{dataset}/{val_id}*.pt"))
                    val_files = [file for file in val_files if not "2Dfeatures" in file]

        test_files = []
        for test_id in test_ids:
                if dim == "2D":
                    test_files.append(glob(f"/home/johannes/Data/SSD_1.9TB/VLM_ICL_GraphRAG/radiomics_classifier/features/{dataset}/{test_id}*_2Dfeatures.pt")[0])
                elif dim == "3D":
                    test_files.extend(glob(f"/home/johannes/Data/SSD_1.9TB/VLM_ICL_GraphRAG/radiomics_classifier/features/{dataset}/{test_id}*.pt"))
                    test_files = [file for file in test_files if not "2Dfeatures" in file]
        
        # load features from .pt files
        X_train = np.array([list(torch.load(f).values()) for f in train_files])
        X_val = np.array([list(torch.load(f).values()) for f in val_files])
        X_test = np.array([list(torch.load(f).values()) for f in test_files])
        y_train = np.array(train_labels)
        y_val = np.array(val_labels)
        y_test = np.array(test_labels)

        # combine train and val sets for nested cross-validation
        X_train_val = np.concatenate([X_train, X_val])
        y_train_val = np.concatenate([y_train, y_val])

        # nested cross validation with random forest with grid search and val data as inner loop
        param_grid = {
            'rf__n_estimators': [100, 200],
            'rf__max_depth': [None, 10, 20],
            'rf__min_samples_split': [2, 5],
            'rf__min_samples_leaf': [1, 2],
            'pca__n_components': [None, 0.90, 0.95]
        }        

        inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        clf = GridSearchCV(Pipeline([
            ('pca', PCA(random_state=42)),
            ('rf', RandomForestClassifier(random_state=42))
        ]), param_grid, cv=inner_cv, scoring='roc_auc')
        clf.fit(X_train_val, y_train_val)

        best_model = clf.best_estimator_
        y_pred = best_model.predict(X_test)
        y_pred_proba = best_model.predict_proba(X_test)[:, 1]
        bacc = balanced_accuracy_score(y_test, y_pred)
        roc_auc = roc_auc_score(y_test, y_pred_proba)
        mcc = matthews_corrcoef(y_test, y_pred)
        print(f"Fold {fold} - Balanced Accuracy: {bacc}")
        print(f"Fold {fold} - ROC AUC: {roc_auc}")
        print(f"Fold {fold} - MCC: {mcc}")
        bacc_list.append(bacc)
        roc_auc_list.append(roc_auc)
        mcc_list.append(mcc)

    print(f"Dataset {dataset} - Mean Balanced Accuracy: {np.mean(bacc_list)}")
    print(f"Dataset {dataset} - Mean ROC AUC: {np.mean(roc_auc_list)}")
    print(f"Dataset {dataset} - Mean MCC: {np.mean(mcc_list)}")

    # save results of folds and mean values to csv
    results_df = pd.DataFrame({
        'mean_balanced_accuracy': np.mean(bacc_list),
        'std_balanced_accuracy': np.std(bacc_list),
        'mean_roc_auc': np.mean(roc_auc_list),
        'std_roc_auc': np.std(roc_auc_list),
        'mean_mcc': np.mean(mcc_list),
        'std_mcc': np.std(mcc_list),
        'fold_balanced_accuracy': bacc_list,
        'fold_roc_auc': roc_auc_list,
        'fold_mcc': mcc_list,
    })
    results_df.to_csv(f"./results/results_{dataset}_{dim}.csv", index=False)


if __name__ == "__main__":

    for dim in [
         "2D", 
         "3D"
         ]:
        for dataset in [
            "brain",
            # "breast",
            # "head-neck",
            # "liver",
            # "kidney",
            # "soft-tissue",
            ]:

	        main(dataset, dim=dim)