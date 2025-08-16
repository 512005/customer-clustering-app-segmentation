import joblib
import streamlit as st
import numpy as np

# تحميل الموديل
model = joblib.load("model.pkl")

st.title("🛒 Wholesale Customer Clustering App")

st.write("input data")

# إدخالات المستخدم (تقدر تزود أو تقلل حسب عدد الفيتشرز في الموديل بتاعك)
fresh = st.number_input("Fresh", min_value=0, step=1)
milk = st.number_input("Milk", min_value=0, step=1)
grocery = st.number_input("Grocery", min_value=0, step=1)
frozen = st.number_input("Frozen", min_value=0, step=1)
detergents = st.number_input("Detergents_Paper", min_value=0, step=1)
delicassen = st.number_input("Delicassen", min_value=0, step=1)

if st.button("predict cluster"):
    # تحويل الإدخالات لمصفوفة numpy
    data = np.array([[fresh, milk, grocery, frozen, detergents, delicassen]])
    prediction = model.predict(data)
    st.success(f"📌 customer cluster:  {prediction[0]}")
