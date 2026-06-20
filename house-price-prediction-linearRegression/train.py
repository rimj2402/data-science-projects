import pandas as pd
import matplotlib.pyplot as plt
import joblib

# load the dataset
df=pd.read_csv("data/house_price.csv")
print(df.shape)
print(df.info())
print(df.describe())
print(df.isnull().sum())

# data visualization
plt.scatter(df["living area"],df["Price"])
plt.xlabel("Living Area")
plt.ylabel("Price")
plt.title("House Price vs Living Area")
plt.show()

# feature and target

X=df[["living area","number of bedrooms","number of bathrooms"]]
y=df["Price"]

# train test split
from sklearn.model_selection import train_test_split

X_train,X_test,y_train,y_test=train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)


# train model
from sklearn.linear_model import LinearRegression
model=LinearRegression()
model.fit(X_train,y_train)

# coefficients
print(model.coef_)
print(model.intercept_)

# prediction
prediction=model.predict([[2200, 3, 2]])
print(prediction)


# model evaluation
from sklearn.metrics import mean_squared_error
from sklearn.metrics import mean_absolute_error
from sklearn.metrics import r2_score

y_pred=model.predict(X_test)

mae=mean_absolute_error(y_test,y_pred)
print("this is mean absolute error")

print(mae)
mse=mean_squared_error(y_test,y_pred)
print("this is mean squared error")
print(mse)
r2=r2_score(y_test,y_pred)
print("this is R-squared")
print(r2)


# visualisation
plt.scatter(y_test,y_pred)

plt.xlabel("Actual Price")

plt.ylabel("Predicted Price")

plt.show()


# save model

joblib.dump(model,"saved_models/model.pkl")

# load model
model=joblib.load("saved_models/model.pkl")
price=model.predict([[2500, 4, 1]])
print("Predicted price for 2500 sq ft, 4 bedrooms, 1 bathroom is: ", price)