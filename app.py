"""
app.py - Flask web application for House Price Prediction
Group 16 | AI130 | Spring 2026

"""

from flask import Flask, request, render_template
import numpy as np
import pickle
import webbrowser

app = Flask(__name__) 

# Load trained model
try:
    model = pickle.load(open("HousePredictModel.pkl", "rb"))
except FileNotFoundError:
    print("Error: HousePredictModel.pkl not found. Please train the model first.")
    model = None


@app.route("/")
def home():
    """Renders the home page with the input form."""
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():
    """
    Reads house features from the form, runs the ML model,
    and returns the predicted price back to the HTML page.
    """
    try:
        GrLivArea   = float(request.form["Gr Liv Area"])
        OveralQual  = float(request.form["Overal Qual"])
        TotalBsmtSF = float(request.form["Total Bsmt SF"])
        YearBuilt   = float(request.form["Year Built"])
        FullBath    = float(request.form["Full Bath"])
        GarageCars  = float(request.form["Garage Cars"])

        features   = np.array([[GrLivArea, OveralQual, TotalBsmtSF, YearBuilt, FullBath, GarageCars]])
        prediction = model.predict(features)

        return render_template("index.html", prediction=round(prediction[0], 2))

    except ValueError:
        return render_template("index.html", prediction="Invalid input! Please enter numbers only.")
    except Exception as e:
        return render_template("index.html", prediction=f"Error: {str(e)}")


if __name__ == "__main__":
    webbrowser.open("http://127.0.0.1:5000")
    app.run(debug=True)