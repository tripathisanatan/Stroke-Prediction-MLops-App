import os
import sys
import numpy as np
import pandas as pd
import pickle
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import GridSearchCV

def save_object(file_path, obj):
    try:
        dir_path = os.path.dirname(file_path)
        os.makedirs(dir_path, exist_ok=True)
        
        with open(file_path, "wb") as file_obj:
            pickle.dump(obj, file_obj)
            
    except Exception as e:
        raise e

def load_object(file_path):
    try:
        with open(file_path, "rb") as file_obj:
            return pickle.load(file_obj)
            
    except Exception as e:
        raise e

def evaluate_models(X_train, y_train, X_test, y_test, models, param):
    try:
        report = {}
        
        for model_name in models:
            model = models[model_name]
            para = param[model_name]
            
            if para:  # Only do GridSearch if parameters are provided
                gs = GridSearchCV(model, para, cv=3, scoring='roc_auc', n_jobs=-1)
                gs.fit(X_train, y_train)
                model = gs.best_estimator_
            else:
                model.fit(X_train, y_train)
            
            # Make predictions
            y_test_pred = model.predict(X_test)
            test_model_score = roc_auc_score(y_test, y_test_pred)
            
            report[model_name] = test_model_score
            
        return report
    
    except Exception as e:
        raise e