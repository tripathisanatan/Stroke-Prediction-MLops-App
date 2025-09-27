import os
import sys
import pandas as pd
import logging
from src.exception import CustomException
from src.utils import load_object

logger = logging.getLogger(__name__)

class PredictPipeline:
    def __init__(self):
        pass

    def predict(self, features):
        try:
            model_path = os.path.join("artifacts", "model.pkl")
            preprocessor_path = os.path.join('artifacts', 'preprocessor.pkl')
            
            logger.info("Loading model and preprocessor")
            model = load_object(file_path=model_path)
            preprocessor = load_object(file_path=preprocessor_path)
            
            logger.info("Transforming features")
            data_scaled = preprocessor.transform(features)
            
            logger.info("Making prediction")
            preds = model.predict(data_scaled)
            return preds
        
        except Exception as e:
            logger.error(f"Error in prediction: {str(e)}")
            raise CustomException(e, sys)

class CustomData:
    def __init__(self, gender: str, age: float, hypertension: int, heart_disease: int,
                 ever_married: str, work_type: str, residence_type: str, 
                 avg_glucose_level: float, bmi: float, smoking_status: str):
        
        # Input validation
        self._validate_inputs(gender, age, hypertension, heart_disease,
                            ever_married, work_type, residence_type,
                            avg_glucose_level, bmi, smoking_status)
        
        self.gender = gender
        self.age = age
        self.hypertension = hypertension
        self.heart_disease = heart_disease
        self.ever_married = ever_married
        self.work_type = work_type
        self.residence_type = residence_type
        self.avg_glucose_level = avg_glucose_level
        self.bmi = bmi
        self.smoking_status = smoking_status

    def _validate_inputs(self, gender, age, hypertension, heart_disease,
                        ever_married, work_type, residence_type,
                        avg_glucose_level, bmi, smoking_status):
        if not isinstance(age, (int, float)) or age < 0:
            raise ValueError("Age must be a positive number")
        if hypertension not in [0, 1]:
            raise ValueError("Hypertension must be 0 or 1")
        if heart_disease not in [0, 1]:
            raise ValueError("Heart disease must be 0 or 1")
        if not isinstance(avg_glucose_level, (int, float)) or avg_glucose_level < 0:
            raise ValueError("Glucose level must be a positive number")
        if not isinstance(bmi, (int, float)) or bmi < 0:
            raise ValueError("BMI must be a positive number")

    def get_data_as_data_frame(self):
        try:
            logger.info("Creating DataFrame from input data")
            custom_data_input_dict = {
                "gender": [self.gender],
                "age": [self.age],
                "hypertension": [self.hypertension],
                "heart_disease": [self.heart_disease],
                "ever_married": [self.ever_married],
                "work_type": [self.work_type],
                "residence_type": [self.residence_type],
                "avg_glucose_level": [self.avg_glucose_level],
                "bmi": [self.bmi],
                "smoking_status": [self.smoking_status],
            }

            return pd.DataFrame(custom_data_input_dict)

        except Exception as e:
            logger.error(f"Error creating DataFrame: {str(e)}")
            raise CustomException(e, sys)