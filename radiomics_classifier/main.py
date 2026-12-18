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

def main(dataset):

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
                train_files.append(glob(f"/home/johannes/Data/SSD_1.9TB/VLM_ICL_GraphRAG/radiomics_classifier/features/{dataset}/{train_id}*.pt")[0])
        val_files = []
        for val_id in val_ids:
                val_files.append(glob(f"/home/johannes/Data/SSD_1.9TB/VLM_ICL_GraphRAG/radiomics_classifier/features/{dataset}/{val_id}*.pt")[0])

        test_files = []
        for test_id in test_ids:
                test_files.append(glob(f"/home/johannes/Data/SSD_1.9TB/VLM_ICL_GraphRAG/radiomics_classifier/features/{dataset}/{test_id}*.pt")[0])
        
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
            ('pca', PCA()),
            ('rf', RandomForestClassifier())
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

if __name__ == "__main__":

    for dataset in [
        # "brain",
        # "breast",
        # "head_neck",
        # "liver",
        # "kidney",
        "soft-tissue",
        "head-neck",
    ]:

	    main(dataset)