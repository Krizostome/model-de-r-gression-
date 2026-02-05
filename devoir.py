import pandas as pd 
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
import matplotlib.pyplot as plt
data = pd.read_csv("jeuxdedonnees_Devoir.csv")
print(data.head())

X = data[['X']]  
y = data['Y']  

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.4, random_state=42)


# Créer et entraîner le modèle de régression linéaire
model = LinearRegression()
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

mse = mean_squared_error(y_test, y_pred)
r2 = r2_score(y_test, y_pred)
print(f"Erreur quadratique moyenne : {mse}")
print(f"Score R^2 : {r2}")

prediction = model.predict([[10.57]])
print('Prédiction pour Y:', round(prediction[0], 2))


plt.scatter(X_test, y_test, color = 'blue', label = 'vrai')
plt.plot(X_test, y_pred, color = 'red', label = 'prédition')
plt.xlabel('Variable independante(X)')
plt.ylabel('Variable dependante(Y)')
plt.title('nuage de point')
print('Coefficient:', model.coef_)
print('Intercept:', model.intercept_)
plt.show()