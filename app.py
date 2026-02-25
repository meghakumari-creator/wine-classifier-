import streamlit as st
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


st.set_page_config(page_title="Wine Quality Prediction", page_icon="🍷")
st.title("🍷 Wine Quality Prediction App")
st.write("Upload a dataset and predict wine quality using a Random Forest Classifier.")


uploaded_file = st.file_uploader("Upload your CSV file", type=["csv"])

if uploaded_file is not None:
    
    data = pd.read_csv(uploaded_file)
    st.subheader("📊 Dataset Preview")
    st.dataframe(data.head())

    
    target_column = st.selectbox("Select the target column (Wine Quality)", data.columns)

    
    X = data.drop(columns=[target_column])
    y = data[target_column]

    
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    model = RandomForestClassifier(random_state=42)
    model.fit(X_train, y_train)

    
    y_pred = model.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    st.subheader("✅ Model Performance")
    st.write(f"**Accuracy:** {acc:.2%}")

    
    st.subheader("🧾 Predict on New Data")

    input_data = {}
    for col in X.columns:
        input_data[col] = st.number_input(
            f"Enter value for {col}",
            value=float(X[col].mean()),
            format="%.4f"
        )

    if st.button("Predict"):
        sample_df = pd.DataFrame([input_data])
        prediction = model.predict(sample_df)[0]
        st.success(f"**Predicted Wine Quality:** {prediction}")

else:
    st.info("⬆️ Please upload a CSV file to start.")
