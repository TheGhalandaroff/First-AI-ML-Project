import pandas as pd
from sklearn.linear_model import LinearRegression
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score

df=pd.read_csv("asan_ai_dataset.csv")

print("Colums:")
print(df.columns.to_list())
print("\nFirst 5 row:")
print(df.head())

df['service_time_avg']=np.random.uniform(1, 30, len(df))
df['needed worker']=(df['service_time_avg'] * df['arrivals'] / 60).astype(int)

print(f"\nNumber of rows: {len(df)}")
print(f"\nMinimum needed worker: {df['needed worker'].min()}")
print(f"Maximum needed worker: {df['needed worker'].max()}")
print(f"Average needed worker: {int(df['needed worker'].mean())}")
print("\nFirst 10 rows:")
print(df[['service_time_avg', 'arrivals', 'needed worker']].head(10))

X = df[['service_time_avg', 'arrivals']]
y=df['needed worker']

model=LinearRegression()
model.fit(X, y)
y_pred=model.predict(X)

print(f"R² Score: {r2_score(y, y_pred):.4f}")
print(f"MAE: {mean_absolute_error(y, y_pred):.2f} hours\n")

plt.figure(figsize=(10, 6))
plt.scatter(df['arrivals'], y, alpha=0.5, label='Actual', color='blue')
plt.scatter(df['arrivals'], y_pred, alpha=0.3, label='Predicted', color='red')
plt.xlabel('Arrivals')
plt.ylabel('Needed workers')
plt.grid(True)
plt.legend()
plt.show()