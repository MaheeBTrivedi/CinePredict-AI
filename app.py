from flask import Flask, render_template, request, jsonify
import joblib
import numpy as np

app = Flask(__name__)

# Load AI Assets
model = joblib.load('movie_model.pkl')
scaler = joblib.load('scaler.pkl')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.json
        budget = float(data.get('budget', 0))
        popularity = float(data.get('popularity', 0))
        runtime = float(data.get('runtime', 0))

        # 1. Validation
        if budget <= 0 or popularity < 0 or runtime < 0:
            return jsonify({'status': 'INVALID ⚠️', 'probability': 0.1, 'color': '#f59e0b', 'note': 'Positive values required'})

        # 2. AI Base Prediction
        budget_log = np.log1p(budget)
        pop_ratio = popularity / (max(budget, 1) / 1000000)
        features = np.array([[budget_log, popularity, runtime, pop_ratio]])
        features_scaled = scaler.transform(features)
        
        # Get raw probability from Random Forest
        raw_prob = model.predict_proba(features_scaled)[0][1]
        
        # 3. TINY BUDGET PENALTY (The Fix for $3, $38, etc.)
        # If budget is extremely low, we apply a dampening factor.
        if budget < 5000:
            # This formula ensures $3 gives a lower rate than $38, 
            # but neither hits 0% or 100% success.
            budget_factor = (np.log10(budget + 1) / 4) # Scale 0.1 to 0.9
            final_prob = (raw_prob * 0.2) + (budget_factor * 0.1) + (popularity * 0.001)
        else:
            final_prob = raw_prob

        percentage = round(max(1.2, min(99.1, final_prob * 100)), 1)
        
        # Visual Styling
        color = '#818cf8' if percentage >= 50 else '#ef4444'
        status = 'SUCCESS 🚀' if percentage >= 50 else 'FAILURE 📉'

        return jsonify({
            'status': status, 
            'probability': percentage, 
            'color': color,
            'note': "Insufficient funding for scale" if percentage < 15 else "Market analysis active"
        })

    except Exception as e:
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)