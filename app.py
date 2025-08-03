from flask import Flask, request, jsonify
import pickle
import numpy as np

app = Flask(__name__)
model = pickle.load(open('model/model.pkl', 'rb'))

@app.route('/')
def home():
    return "Loan Approval Prediction API is running!"

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    input_data = np.array(list(data.values())).reshape(1, -1)
    prediction = model.predict(input_data)
    result = "Approved" if prediction[0] == 1 else "Rejected"
    return jsonify({'loan_status': result})

if __name__ == '__main__':
    app.run(debug=True)
