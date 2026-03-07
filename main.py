import pandas as pd
import joblib
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor

data = pd.read_csv("houseprice.csv")

print(data.head()) #prints the first 5 lines of the dataset. used to check if the dataset is loaded
print(data.shape) #prints the number of rows and columns (rows, columns)
print(data.columns) #shows the columns (horizontal)
print(data.info()) #gives weather the column is an integer or object
print(data.isnull().sum()) #checks for missing data and sums them up
print(data.describe())

binary_col = [
    'mainroad',
    'guestroom',
    'basement',
    'hotwaterheating',
    'airconditioning',
    'prefarea',          
]

for col in binary_col:
    data[col] = data[col].map({"yes":1, "no":0}) # for a ml model to understand, we change the yes to 1 and no to 0

data=(pd.get_dummies(data, columns=['furnishingstatus'], drop_first=True))

print("\n encoded dataset preview!")

print(data.head()) #ENADAAA COMMENTS IRUKU NU PAKURIYAAA. COMMENTS IRUNTHA AI CODE ILA DAA EN REFERNCE KU NAA ADIPAN DAA VENNAAAA

x = data.drop("price", axis = 1)
y = data["price"]
#training

X_train, X_test, y_train, y_test = train_test_split(
    x, y,
    test_size=0.2, # allocates 20% of data from the dataset for testing
    random_state=42
)

print("training data shape :", X_train.shape)
print("testing data shape :", X_test.shape)

model = LinearRegression()
model.fit(X_train, y_train)

ypred = model.predict(X_test)

print("prediction = ",ypred[:5])
print("actual = ", y_test[:5])

mae = mean_absolute_error(y_test, ypred)
mse = mean_squared_error(y_test, ypred)
rmse = mse ** 0.5
r2 = r2_score(y_test, ypred)

print("\n Model Evaluation")
print("MAE", mae)
print("MSE", mse)
print("RMSE", rmse)
print("R2 SCORE", r2)

coeff = pd.DataFrame({
    "Features": x.columns,
    "Weight": model.coef_
})

print(coeff.sort_values(by="Weight",ascending=False))

corelation = data.corr()
print(corelation["price"].sort_values(ascending=False))

rf_algo = RandomForestRegressor(
    n_estimators=100,
    random_state=42
)

rf_algo.fit(X_train, y_train)
rf_pred = rf_algo.predict(X_test)

rf_mae = mean_absolute_error(y_test, rf_pred)
rf_mse = mean_squared_error(y_test, rf_pred)
rf_rmse = rf_mse **0.5
rf_r2 = r2_score(y_test, rf_pred)
print("\nRandom Forest Results")
print("MAE", rf_mae)
print("RMSE", rf_rmse)
print("R2", rf_r2)

important = pd.DataFrame({
    "Features": x.columns,
    "Importance": rf_algo.feature_importances_
})

print(important.sort_values(by="Importance", ascending=False))

plt.scatter(y_test, ypred)
plt.xlabel("Actual Price")
plt.ylabel("Predicted Price")
plt.title("Actual vs Predicted Prices")
plt.show()

residuals = y_test - ypred

plt.scatter(ypred, residuals)
plt.xlabel("Predicted Price")
plt.ylabel("Residual Error")
plt.title("Residual Plot")
plt.show()

joblib.dump(model, "houseprice_model.pkl")