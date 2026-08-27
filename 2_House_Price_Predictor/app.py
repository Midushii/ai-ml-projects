import pandas as pd
import pickle

from flask import Flask, render_template, request

app = Flask(__name__)

# Load the cleaned dataset
data = pd.read_csv("Cleaned_Housedata.csv")

# Load the trained Ridge model
pipe = pickle.load(open("RidgeHouseModel.pkl", "rb"))


@app.route("/")
def index():

    locations = sorted(data["location"].unique())

    return render_template(
        "index.html",
        locations=locations
    )


@app.route("/predict", methods=["POST"])
def predict():

    location = request.form.get("location")
    bhk = float(request.form.get("bhk"))
    bath = float(request.form.get("bath"))
    sqft = float(request.form.get("total_sqft"))

    print("Input received:")
    print("Location:", location)
    print("BHK:", bhk)
    print("Bathroom:", bath)
    print("Square Feet:", sqft)

    input_data = pd.DataFrame(
        [[location, sqft, bath, bhk]],
        columns=["location", "total_sqft", "bath", "bhk"]
    )

    prediction = pipe.predict(input_data)[0]

    return str(round(prediction, 2))


if __name__ == "__main__":
    app.run(
        host="127.0.0.1",
        port=5001,
        debug=True
    )