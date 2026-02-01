import streamlit as st
import numpy as np
import tensorflow as tf
from sklearn.preprocessing import StandardScaler,LabelEncoder,OneHotEncoder
import pandas as pd
import pickle

#load the model 
model = tf.keras.models.load_model('regression_model.h5')

with open('label_encoder_gender.pkl','rb') as file:
    label_encoder_gender = pickle.load(file)

with open('one_hot_encoder_geo.pkl','rb') as file:
    one_hot_encoder_geo = pickle.load(file)

with open('scaler.pkl','rb') as file:
    scaler = pickle.load(file)

#streamlit app

st.title("Customer Salary prediction")

geography = st.selectbox('Geography',one_hot_encoder_geo.categories_[0])
gender = st.selectbox('Gender',label_encoder_gender.classes_)
age = st.slider('Age',18,92)
balance = st.number_input("Balance")
credit_score = st.number_input("Credit Score")
tenure = st.number_input("Tenure")
num_prod = st.slider("Number of Products",1,4)
credit_card = st.selectbox("Has credit card",['Yes','No'])
is_active = st.selectbox("Is active member",['Yes','No'])
exited = st.selectbox("Exited",['Yes','No'])

credit_card_num = 1 if credit_card=='Yes' else 0
is_active_num = 1 if is_active=='Yes' else 0
exited_num = 1 if exited=='Yes' else 0
#input data
input_data = pd.DataFrame({
'CreditScore':[credit_score],
'Gender': [label_encoder_gender.transform([gender])[0]],
'Age': [age],
'Tenure': [tenure],
'Balance': [balance],
'NumOfProducts':[num_prod],
'HasCrCard': [credit_card_num],
'IsActiveMember': [is_active_num],
'Exited': [exited_num]
})

geo_encoded = one_hot_encoder_geo.transform([[geography]]).toarray()
geo_encoded_df = pd.DataFrame(geo_encoded,columns=one_hot_encoder_geo.get_feature_names_out(['Geography']))

input_data = pd.concat([input_data.reset_index(drop=True),geo_encoded_df],axis=1)

#scaling
input_data_scaled = scaler.transform(input_data)


prediction = model.predict(input_data_scaled)
prediction_sal = prediction[0][0]

st.write(f"Predicted salary:{prediction_sal:.2f}")