# app.py
import os
import sys
import json
import requests
import pandas as pd
from flask import Flask, request, jsonify

# Add project root to sys.path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# --- Configurable toggle ---
USE_REMOTE_MODEL = os.getenv("USE_REMOTE_MODEL", "true").lower() == "true"
MLFLOW_MODEL_URL = os.getenv("MLFLOW_MODEL_URL", "http://model:6000/invocations")

if not USE_REMOTE_MODEL:
    # Only import local pipeline when needed
    from src.pipeline.predict_pipeline import CustomData, PredictPipeline
    print("📦 Using LOCAL model pipeline (.pkl)")
else:
    print(f"🌐 Using REMOTE MLflow model at: {MLFLOW_MODEL_URL}")

app = Flask(__name__)

@app.route('/')
def home():
    return '''
    <html>
    <head><title>Stroke Risk Predictor</title></head>
    <body style="font-family: Arial; text-align:center; padding:50px;">
        <h1>🧠 Stroke Risk Predictor</h1>
        <p>Predict stroke risk using a Machine Learning model.</p>
        <a href="/predictdata">Start Prediction</a><br><br>
        <a href="/api/predict">API Docs</a> | <a href="/health">Health Check</a>
    </body>
    </html>
    '''

@app.route('/predictdata', methods=['GET', 'POST'])
def predict_datapoint():
    if request.method == 'GET':
        return '''
        <html>
        <head><title>Stroke Prediction Form</title></head>
        <body style="font-family: Arial; padding: 40px;">
            <h1>Stroke Risk Prediction</h1>
            <form method="post">
                Gender: <select name="gender"><option>Male</option><option>Female</option></select><br><br>
                Age: <input type="number" name="age" required><br><br>
                Hypertension: <select name="hypertension"><option value="0">No</option><option value="1">Yes</option></select><br><br>
                Heart Disease: <select name="heart_disease"><option value="0">No</option><option value="1">Yes</option></select><br><br>
                Ever Married: <select name="ever_married"><option>No</option><option>Yes</option></select><br><br>
                Work Type: 
                <select name="work_type">
                    <option>Private</option><option>Self-employed</option><option>Govt_job</option>
                    <option>children</option><option>Never_worked</option>
                </select><br><br>
                Residence Type: <select name="residence_type"><option>Urban</option><option>Rural</option></select><br><br>
                Avg Glucose Level: <input type="number" step="0.01" name="avg_glucose_level" required><br><br>
                BMI: <input type="number" step="0.01" name="bmi" required><br><br>
                Smoking Status: 
                <select name="smoking_status">
                    <option>never smoked</option><option>formerly smoked</option><option>smokes</option><option>Unknown</option>
                </select><br><br>
                <button type="submit">🔮 Predict</button>
            </form>
        </body>
        </html>
        '''
    else:
        try:
            input_data = {
                "gender": request.form.get("gender"),
                "age": float(request.form.get("age")),
                "hypertension": int(request.form.get("hypertension")),
                "heart_disease": int(request.form.get("heart_disease")),
                "ever_married": request.form.get("ever_married"),
                "work_type": request.form.get("work_type"),
                "residence_type": request.form.get("residence_type"),
                "avg_glucose_level": float(request.form.get("avg_glucose_level")),
                "bmi": float(request.form.get("bmi")),
                "smoking_status": request.form.get("smoking_status")
            }

            if USE_REMOTE_MODEL:
                # 🌐 Forward to MLflow model server
                payload = {"dataframe_records": [input_data]}
                headers = {"Content-Type": "application/json"}
                response = requests.post(MLFLOW_MODEL_URL, headers=headers, data=json.dumps(payload))
                result = response.json()["predictions"][0]
            else:
                # 🧠 Use local model
                custom_data = CustomData(**input_data)
                pred_df = custom_data.get_data_as_data_frame()
                result = PredictPipeline().predict(pred_df)[0]

            prediction_text = "High Risk of Stroke" if result == 1 else "Low Risk of Stroke"
            risk_color = "#ff4444" if result == 1 else "#44aa44"
            risk_icon = "⚠️" if result == 1 else "✅"

            return f"""
            <html><body style='font-family: Arial; padding:40px; text-align:center;'>
            <h1>🎯 Prediction Result</h1>
            <div style='background:{risk_color}; color:white; padding:20px; border-radius:10px;'>
                <h2>{risk_icon} {prediction_text}</h2>
            </div>
            <a href='/predictdata'>🔄 Try Again</a> | <a href='/'>🏠 Home</a>
            </body></html>
            """

        except Exception as e:
            return f"<h1>❌ Prediction Failed</h1><pre>{e}</pre>", 500

@app.route('/api/predict', methods=['POST'])
def api_predict():
    try:
        data = request.get_json()

        if USE_REMOTE_MODEL:
            payload = {"dataframe_records": [data]}
            headers = {"Content-Type": "application/json"}
            response = requests.post(MLFLOW_MODEL_URL, headers=headers, data=json.dumps(payload))
            pred = response.json()["predictions"][0]
        else:
            custom_data = CustomData(**data)
            pred_df = custom_data.get_data_as_data_frame()
            pred = PredictPipeline().predict(pred_df)[0]

        return jsonify({
            "prediction": int(pred),
            "risk_level": "High Risk" if pred == 1 else "Low Risk",
            "status": "success"
        })
    except Exception as e:
        return jsonify({"error": str(e), "status": "error"}), 500

@app.route('/health')
def health_check():
    return jsonify({
        "status": "healthy",
        "mode": "remote" if USE_REMOTE_MODEL else "local",
        "mlflow_model_url": MLFLOW_MODEL_URL if USE_REMOTE_MODEL else None,
        "timestamp": str(pd.Timestamp.now())
    })

if __name__ == "__main__":
    print("🚀 Starting Stroke Prediction App...")
    print(f"📍 Mode: {'REMOTE (MLflow)' if USE_REMOTE_MODEL else 'LOCAL (.pkl)'}")
    print(f"📍 Flask: http://0.0.0.0:5000")
    app.run(host="0.0.0.0", port=5000, debug=True)
