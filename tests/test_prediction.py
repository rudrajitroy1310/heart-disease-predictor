"""
Interactive CLI to test the heart disease predictor from the terminal,
without needing to run the Flask app.

Run from the project root:  python tests/test_prediction.py
"""
import sys
from pathlib import Path

sys.path.append(str(Path(__file__).resolve().parent.parent / "app"))
from predict import HeartDiseasePredictor


def get_input(prompt, valid_type=float, valid_values=None):
    while True:
        try:
            user_input = valid_type(input(prompt))
            if valid_values is not None and user_input not in valid_values:
                print(f"Please enter one of the following valid options: {sorted(valid_values)}")
                continue
            return user_input
        except ValueError:
            print(f"Invalid input. Please enter a valid {valid_type.__name__}.")


def get_user_data():
    print("Heart Disease Risk Assessment")
    print("=" * 40)

    age = get_input("Age: ", float)
    sex = get_input("Sex (0=Female, 1=Male): ", int, {0, 1})
    cp = get_input("Chest Pain Type (0-3): ", int, {0, 1, 2, 3})
    trestbps = get_input("Resting Blood Pressure (mmHg): ", float)
    chol = get_input("Cholesterol (mg/dl): ", float)
    fbs = get_input("Fasting Blood Sugar > 120 mg/dl? (0/1): ", int, {0, 1})
    restecg = get_input("Resting ECG (0-2): ", int, {0, 1, 2})
    thalach = get_input("Max Heart Rate: ", float)
    exang = get_input("Exercise Induced Angina? (0/1): ", int, {0, 1})
    oldpeak = get_input("ST Depression (oldpeak): ", float)
    slope = get_input("Slope of Peak Exercise ST (0-2): ", int, {0, 1, 2})
    ca = get_input("Number of Major Vessels (0-4): ", int, {0, 1, 2, 3, 4})
    thal = get_input("Thalassemia (0-3): ", int, {0, 1, 2, 3})

    return {
        'age': age, 'sex': sex, 'cp': cp, 'trestbps': trestbps, 'chol': chol,
        'fbs': fbs, 'restecg': restecg, 'thalach': thalach, 'exang': exang,
        'oldpeak': oldpeak, 'slope': slope, 'ca': ca, 'thal': thal,
    }


def display_result(result):
    print("\n" + "=" * 50)
    print("HEART DISEASE RISK ASSESSMENT")
    print("=" * 50)
    print(f"Model used: {result['model_used']}")
    print(f"Prediction: {result['prediction_text']}")
    print(f"Risk Level: {result['risk_level']}")
    if result['has_probability']:
        print(f"Probability of Disease: {result['probability_disease']}%")
        print(f"Probability of No Disease: {result['probability_no_disease']}%")
    print("=" * 50)


def main():
    print("Loading model...")
    predictor = HeartDiseasePredictor()

    while True:
        user_data = get_user_data()
        print("\nAnalyzing...")
        result = predictor.predict(user_data)
        display_result(result)

        again = input("\nCheck another patient? (y/n): ").strip().lower()
        if again not in ('y', 'yes'):
            print("Done. Stay healthy!")
            break


if __name__ == "__main__":
    main()
