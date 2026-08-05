from flask import Flask, render_template, request, jsonify
import sys
from pathlib import Path
import warnings

warnings.filterwarnings("ignore", category=UserWarning)
sys.path.append(str(Path(__file__).resolve().parent))

from predict import HeartDiseasePredictor

app = Flask(__name__, template_folder='../templates', static_folder='../static')
predictor = HeartDiseasePredictor()

# field name -> (python type, allowed values or None)
FIELDS = {
    'age': (float, None),
    'sex': (int, {0, 1}),
    'cp': (int, {0, 1, 2, 3}),
    'trestbps': (float, None),
    'chol': (float, None),
    'fbs': (int, {0, 1}),
    'restecg': (int, {0, 1, 2}),
    'thalach': (float, None),
    'exang': (int, {0, 1}),
    'oldpeak': (float, None),
    'slope': (int, {0, 1, 2}),
    'ca': (int, {0, 1, 2, 3, 4}),
    'thal': (int, {0, 1, 2, 3}),
}


@app.route('/')
def home():
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    try:
        user_input = {}
        for field, (cast, allowed) in FIELDS.items():
            raw = request.form.get(field)
            if raw is None or raw == '':
                return jsonify({'success': False, 'message': f'Missing field: {field}'}), 400
            try:
                value = cast(raw)
            except ValueError:
                return jsonify({'success': False, 'message': f'Invalid value for {field}'}), 400
            if allowed is not None and value not in allowed:
                return jsonify({'success': False, 'message': f'Invalid value for {field}: must be one of {sorted(allowed)}'}), 400
            user_input[field] = value

        result = predictor.predict(user_input)
        return jsonify({
            'success': True,
            'prediction': result['prediction'],
            'probability': result.get('probability_disease'),
            'risk_level': result['risk_level'],
            'model_used': result.get('model_used'),
            'message': 'Prediction successful',
        })
    except Exception as e:
        return jsonify({'success': False, 'message': f'Error: {str(e)}'}), 500


if __name__ == '__main__':
    app.run(host='127.0.0.1', port=5000, debug=True)