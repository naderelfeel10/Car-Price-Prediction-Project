import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import r2_score,mean_absolute_error,mean_squared_error
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.linear_model import Ridge
import preprocessing
import pickle


df = pd.read_csv(r"D:\ML\1 project-nyc-taxi-trip-duration\Trip_durationProject\car_price_prediction\data.csv")

train_set , temp_set = train_test_split(df, test_size=0.4, random_state=42)
val_set , test_set = train_test_split(temp_set, test_size=0.5, random_state=42)

X_train, y_train, X_val, y_val = preprocessing.preprocess_train_val(train_set, val_set)
_, _, X_test, y_test = preprocessing.preprocess_train_val(train_set, test_set)


print(X_train.shape, y_train.shape)
print(X_val.shape, y_val.shape)
print(X_test.shape, y_test.shape)

model = LinearRegression()

model.fit(X_train,y_train)
y_train_pred = model.predict(X_train)
r2 = r2_score(y_train,y_train_pred)
mae = mean_absolute_error(y_train,y_train_pred)
rmse = np.sqrt(mean_squared_error(y_train,y_train_pred))

print("tain r2 : ",r2)
print("train mae : ",mae)
print("train mse : ",rmse)
print('------------------------')

y_val_predict = model.predict(X_val)
r2 = r2_score(y_val,y_val_predict)
mae = mean_absolute_error(y_val,y_val_predict)
rmse = np.sqrt(mean_squared_error(y_val,y_val_predict))

print("val r2 : ",r2)
print("val mae : ",mae)
print("val mse : ",rmse)
print('------------------------')
y_test_predict = model.predict(X_test)
r2 = r2_score(y_test,y_test_predict)
mae = mean_absolute_error(y_test,y_test_predict)
rmse = np.sqrt(mean_squared_error(y_test,y_test_predict))


print("test r2 : ",r2)
print("test mae : ",mae)
print("test mse : ",rmse)
print('------------------------')



model_path = r"D:\ML\1 project-nyc-taxi-trip-duration\Trip_durationProject\car_price_prediction\model.pkl"

# Save
with open(model_path, "wb") as f:
    pickle.dump(model, f)





plt.figure(figsize=(8, 6))
plt.scatter(y_test, y_test_predict, alpha=0.5)

lims = [min(y_test.min(), y_test_predict.min()), 
        max(y_test.max(), y_test_predict.max())]
plt.plot(lims, lims, 'r--', lw=2)

plt.xlabel("Actual PRICE")
plt.ylabel("Predicted PRICE")
plt.title("Actual vs Predicted PRICE")
plt.grid(True, linestyle="--", alpha=0.7)
plt.show()
