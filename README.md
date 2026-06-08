import streamlit as st
import pandas as pd
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

st.set_page_config(
    page_title="House Price Prediction",
    layout="centered"
)

st.title("House Price Prediction Using Machine Learning")

st.write(
    "This app predicts house price based on area, bedrooms, bathrooms, "
    "stories, and parking spaces."
)

data = {
    "area": [1000, 1500, 1800, 2400, 3000, 3500, 4000, 4500, 5000, 5500],
    "bedrooms": [2, 3, 3, 4, 4, 5, 5, 5, 6, 6],
    "bathrooms": [1, 2, 2, 3, 3, 4, 4, 4, 5, 5],
    "stories": [1, 1, 2, 2, 2, 3, 3, 3, 4, 4],
    "parking": [1, 1, 2, 2, 3, 3, 4, 4, 4, 5],
    "price": [2000000, 3500000, 4200000, 6000000, 7200000,
              8500000, 9800000, 11000000, 12500000, 14000000]
}

df = pd.DataFrame(data)

st.subheader("Dataset")
st.dataframe(df)

X = df[["area", "bedrooms", "bathrooms", "stories", "parking"]]
y = df["price"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

model = LinearRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)

st.subheader("Model Performance")
st.write("Mean Absolute Error:", round(mae, 2))
st.write("R2 Score:", round(r2, 2))

st.subheader("Enter House Details")

area = st.number_input("Area in square feet", min_value=500, max_value=10000, value=2500)
bedrooms = st.number_input("Number of Bedrooms", min_value=1, max_value=10, value=3)
bathrooms = st.number_input("Number of Bathrooms", min_value=1, max_value=10, value=2)
stories = st.number_input("Number of Stories", min_value=1, max_value=5, value=2)
parking = st.number_input("Parking Spaces", min_value=0, max_value=10, value=1)

if st.button("Predict House Price"):
    input_data = pd.DataFrame({
        "area": [area],
        "bedrooms": [bedrooms],
        "bathrooms": [bathrooms],
        "stories": [stories],
        "parking": [parking]
    })

    predicted_price = model.predict(input_data)[0]

    st.success("Predicted House Price: Rs. {:,.2f}".format(predicted_price))
