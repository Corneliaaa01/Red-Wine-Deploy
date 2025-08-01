from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np

app = Flask(__name__)

# Load model
with open("model/model_random_forest.pkl", "rb") as model_file:
    model = pickle.load(model_file)

# Label hasil prediksi
LABEL = ["Buruk 🍷", "Baik 🍷"]

# Fitur yang digunakan
FEATURES = ['alcohol', 'sulphates', 'volatile acidity', 'density', 'citric acid']

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()

        # Ambil nilai-nilai sesuai urutan fitur
        input_data = [float(data[feature]) for feature in FEATURES]
        input_array = np.array(input_data).reshape(1, -1)

        pred = model.predict(input_array)[0]
        label = LABEL[pred]

        return jsonify({'prediction': label})
    except Exception as e:
        print("❌ ERROR:", e)
        return jsonify({'error': str(e)}), 400

if __name__ == '__main__':
    app.run(debug=True)
