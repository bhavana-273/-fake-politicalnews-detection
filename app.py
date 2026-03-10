from flask import Flask, render_template, request
import pickle
import re

app = Flask(__name__)

model = pickle.load(open("model/model.pkl", "rb"))
vectorizer = pickle.load(open("model/vectorizer.pkl", "rb"))

def clean_text(text):

    text = text.lower()
    text = re.sub(r'[^a-zA-Z ]','',text)

    return text


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    news = request.form["news"]

    if len(news.split()) < 8:
        return render_template(
            "index.html",
            prediction="Please enter a longer news sentence",
            confidence=0,
            color="orange",
            highlighted_text=news
        )

    cleaned = clean_text(news)

    vector = vectorizer.transform([cleaned])

    prediction = model.predict(vector)[0]

    probabilities = model.predict_proba(vector)[0]

    confidence = round(max(probabilities)*100,2)

    if prediction == 1:
        result = "Fake News"
        color = "red"
    else:
        result = "Real News"
        color = "green"

    return render_template(
        "index.html",
        prediction=result,
        confidence=confidence,
        color=color,
        highlighted_text=news
    )


if __name__ == "__main__":
    app.run(debug=True)