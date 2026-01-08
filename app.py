from flask import Flask, render_template, request, jsonify
import pickle
import numpy as np

# Load model and scaler
model = pickle.load(open("remodels.pkl", "rb"))
scaler = pickle.load(open("scalings.pkl", "rb"))

app = Flask(__name__)


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    try:
        open_price = float(request.form["open"])
        high_price = float(request.form["high"])
        low_price = float(request.form["low"])

        # Prepare input (same order as training)
        input_data = np.array([[open_price, high_price, low_price]])

        # Scale input
        scaled_input = scaler.transform(input_data)

        # Predict close price
        prediction = model.predict(scaled_input)[0]

        return render_template(
            "index.html",
            prediction_text=f"Predicted Close Price: {round(prediction, 2)}"
        )

    except Exception as e:
        return render_template(
            "index.html",
            prediction_text=f"Error: {str(e)}"
        )


if __name__ == "__main__":
    app.run(debug=True)
