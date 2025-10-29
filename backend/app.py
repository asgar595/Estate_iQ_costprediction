from flask import Flask, request, jsonify
from flask_cors import CORS
import joblib
import pandas as pd

app = Flask(__name__)
CORS(app)

# Load trained model (assumed to be a pipeline)
model = joblib.load('house_price_model.pkl')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        total_sqft = float(data['sqft'])   # Rename to match model
        bath = float(data['bath'])
        bhk = float(data['bhk'])
        location = data['location']

        # Build input DataFrame
        input_df = pd.DataFrame([{
            'total_sqft': total_sqft,
            'bath': bath,
            'bhk': bhk,
            'location': location
        }])

        # Predict using the trained pipeline
        prediction = model.predict(input_df)[0]
        return jsonify({'predicted_price': round(prediction, 2)})

    except Exception as e:
        return jsonify({'error': str(e)}), 500

if __name__ == '__main__':
    app.run(port=5001, debug=True)
