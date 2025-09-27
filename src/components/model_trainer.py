import os
import sys
from dataclasses import dataclass

from sklearn.ensemble import (
    AdaBoostClassifier,
    GradientBoostingClassifier,
    RandomForestClassifier,
)
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.utils import save_object, evaluate_models

@dataclass
class ModelTrainerConfig:
    trained_model_file_path = os.path.join("artifacts", "model.pkl")

class ModelTrainer:
    def __init__(self):
        self.model_trainer_config = ModelTrainerConfig()

    def initiate_model_trainer(self, train_array, test_array):
        try:
            print("Split training and test input data")
            X_train, y_train, X_test, y_test = (
                train_array[:, :-1],
                train_array[:, -1],
                test_array[:, :-1],
                test_array[:, -1]
            )
            
            models = {
                "Random Forest": RandomForestClassifier(random_state=42),
                "Decision Tree": DecisionTreeClassifier(random_state=42),
                "Logistic Regression": LogisticRegression(random_state=42),
                "XGBClassifier": XGBClassifier(eval_metric='logloss', random_state=42),
            }
            
            params = {
                "Random Forest": {
                    'n_estimators': [50, 100],
                    'max_depth': [5, 10]
                },
                "Decision Tree": {
                    'max_depth': [5, 10, 15]
                },
                "Logistic Regression": {},
                "XGBClassifier": {
                    'n_estimators': [50, 100],
                    'max_depth': [3, 5]
                }
            }

            print("Starting model evaluation...")
            model_report: dict = evaluate_models(X_train=X_train, y_train=y_train, X_test=X_test, y_test=y_test,
                                                models=models, param=params)
            
            print("Model Report:")
            for model_name, score in model_report.items():
                print(f"{model_name}: {score:.4f}")
            
            # Get the best model score from dict
            best_model_score = max(sorted(model_report.values()))
            
            # Get the best model name from dict
            best_model_name = list(model_report.keys())[
                list(model_report.values()).index(best_model_score)
            ]
            best_model = models[best_model_name]

            if best_model_score < 0.6:
                print("No best model found with score > 0.6")
                
            print(f"Best found model: {best_model_name} with score: {best_model_score}")

            # Train the best model on full training data
            if params[best_model_name]:
                from sklearn.model_selection import GridSearchCV
                gs = GridSearchCV(best_model, params[best_model_name], cv=3, scoring='roc_auc')
                gs.fit(X_train, y_train)
                best_model = gs.best_estimator_
            else:
                best_model.fit(X_train, y_train)

            save_object(
                file_path=self.model_trainer_config.trained_model_file_path,
                obj=best_model
            )

            predicted = best_model.predict(X_test)
            roc_auc_score_result = roc_auc_score(y_test, predicted)
            return roc_auc_score_result
            
        except Exception as e:
            print(f"Error in model training: {e}")
            raise e