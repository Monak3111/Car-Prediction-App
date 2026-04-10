import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# ML
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn import metrics

pd.read_csv("car data.csv")

df = pd.read_csv("car data.csv")
print(df.head())

df.drop(['Car_Name'], axis=1, inplace=True)

df['Current_Year'] = 2026
df['Car_Age'] = df['Current_Year'] - df['Year']
df.drop(['Year', 'Current_Year'], axis=1, inplace=True)

df = pd.get_dummies(df)

X = df.drop(['Selling_Price'], axis=1)
y = df['Selling_Price']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = RandomForestRegressor()
model.fit(X_train, y_train)

predictions = model.predict(X_test)

print("MAE:", metrics.mean_absolute_error(y_test, predictions))
print("MSE:", metrics.mean_squared_error(y_test, predictions))
print("RMSE:", np.sqrt(metrics.mean_squared_error(y_test, predictions)))

import pickle

file = open('car_price_model.pkl', 'wb')
pickle.dump(model, file)

pickle.dump(X.columns, open("columns.pkl", "wb"))