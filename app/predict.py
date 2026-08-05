import pandas as pd
import pickle
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent / "models"


class HeartDiseasePredictor:

    def __init__(self):
        self.best_model = None
        self.all_models = None
        self.scaler = None
        self.feature_names = None
        self.model_info = None
        self.load_models()

    def load_models(self):
        """Load saved models and preprocessing tools."""
        self.best_model = pickle.load(open(MODELS_DIR / "heartmodel.pkl", "rb"))
        self.scaler = pickle.load(open(MODELS_DIR / "scaler.pkl", "rb"))
        self.feature_names = pickle.load(open(MODELS_DIR / "feature_names.pkl", "rb"))

        try:
            self.all_models = pickle.load(open(MODELS_DIR / "all_models.pkl", "rb"))
            self.model_info = pickle.load(open(MODELS_DIR / "model_info.pkl", "rb"))
            print("All models loaded successfully!")
            print(f"  Best model: {self.model_info['best_model_name']}")
            print(f"  Available models: {len(self.all_models)}")
        except FileNotFoundError:
            print("Only best model loaded (all_models.pkl / model_info.pkl not found)")
            self.all_models = None
            self.model_info = None

    def preprocess_input(self, user_input):
        """Convert a user input dict into the model's expected feature format."""
        df = pd.DataFrame([user_input])
        categorical_cols = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal']
        df = pd.get_dummies(df, columns=categorical_cols)

        # Add any one-hot columns that this single row didn't produce
        for col in self.feature_names:
            if col not in df.columns:
                df[col] = 0

        # Reorder to match training order
        df = df[self.feature_names]

        numeric_cols = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
        cols_to_scale = [c for c in numeric_cols if c in df.columns]
        if cols_to_scale:
            df[cols_to_scale] = self.scaler.transform(df[cols_to_scale])

        return df

    def predict(self, user_input, model_name=None):
        """Make a prediction with the specified model, or the best model by default."""
        processed = self.preprocess_input(user_input)

        if model_name is None:
            model = self.best_model
            model_display_name = self.model_info['best_model_name'] if self.model_info else "Best Model"
        elif self.all_models and model_name in self.all_models:
            model = self.all_models[model_name]['model']
            model_display_name = model_name.replace('_', ' ').title()
        else:
            model = self.best_model
            model_display_name = "Best Model"

        prediction = int(model.predict(processed)[0])

        try:
            prob = model.predict_proba(processed)[0]
            prob_no_disease = round(float(prob[0]) * 100, 2)
            prob_disease = round(float(prob[1]) * 100, 2)
            has_prob = True
            risk_level = self.get_risk_level(prob[1])
        except AttributeError:
            prob_no_disease = None
            prob_disease = None
            has_prob = False
            risk_level = "High Risk" if prediction == 1 else "Low Risk"

        result = {
            'model_used': model_display_name,
            'prediction': prediction,
            'prediction_text': 'Heart Disease Risk' if prediction == 1 else 'Low Heart Disease Risk',
            'risk_level': risk_level,
            'has_probability': has_prob,
        }
        if has_prob:
            result['probability_no_disease'] = prob_no_disease
            result['probability_disease'] = prob_disease

        return result

    def predict_all_models(self, user_input):
        """Get predictions from every trained model, for comparison."""
        if self.all_models is None:
            return {'best_model': self.predict(user_input)}
        return {name: self.predict(user_input, name) for name in self.all_models}

    def get_risk_level(self, probability):
        if probability >= 0.7:
            return "High Risk"
        elif probability >= 0.4:
            return "Moderate Risk"
        return "Low Risk"


def main():
    predictor = HeartDiseasePredictor()

    sample_input = {
        'age': 63, 'sex': 1, 'cp': 3, 'trestbps': 145, 'chol': 233,
        'fbs': 1, 'restecg': 0, 'thalach': 150, 'exang': 0,
        'oldpeak': 2.3, 'slope': 0, 'ca': 0, 'thal': 1,
    }

    result = predictor.predict(sample_input)
    print("\nSample prediction:")
    print(f"  Model: {result['model_used']}")
    print(f"  Prediction: {result['prediction_text']}")
    print(f"  Risk Level: {result['risk_level']}")
    if result['has_probability']:
        print(f"  Probability of Disease: {result['probability_disease']}%")


if __name__ == "__main__":
    main()