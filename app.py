from flask import Flask, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

# Load model
model = joblib.load("eduaccess_model.pkl")

@app.route("/")
def home():
    return "EduAccess AI API Running 🚀"

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.json
        
        # Convert input into array
        input_data = np.array([[
            data["age"],
            data["gender"],
            data["native_language"],
            data["medium_of_instruction"],
            data["migration_type"],
            data["prev_marks"],
            data["current_marks"],
            data["math_score"],
            data["science_score"],
            data["language_score"],
            data["attendance"],
            data["english_proficiency"],
            data["understanding_level"],
            data["communication_difficulty"],
            data["homework_completion"],
            data["study_time"],
            data["doubt_frequency"],
            data["online_learning"],
            data["language_mismatch"],
            data["teacher_support"],
            data["peer_interaction"],
            data["social_discomfort"],
            data["device_access"],
            data["internet_access"],
            data["study_material_access"],
            data["stress_level"],
            data["confidence_level"],
            data["adaptation_score"],
            data["performance_drop"],
            data["engagement_score"],
            data["resource_score"],
            data["language_barrier_score"]
        ]])

        # Predict
        prediction = model.predict(input_data)[0]

        # Convert output
        if prediction == 0:
            result = "No Learning Gap"
        elif prediction == 1:
            result = "Moderate Learning Gap"
        else:
            result = "Severe Learning Gap"

        # 🔥 Recommendation Logic (CORRECT PLACE)
        if prediction == 2:
            if data["english_proficiency"] == 0:
                recommendation = "Focus on basic English learning, use visual learning apps and bilingual content."
            elif data["performance_drop"] > 25:
                recommendation = "Revise previous concepts, follow structured study plan, attend remedial classes."
            else:
                recommendation = "Provide personalized mentoring and reduce stress with guided learning."

        elif prediction == 1:
            recommendation = "Improve consistency, increase study time, and practice weak subjects."

        else:
            recommendation = "Student is performing well. Maintain current study habits."

        return jsonify({
            "prediction": result,
            "recommendation": recommendation
        })

    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == "__main__":
    app.run(debug=True)