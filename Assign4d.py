import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.preprocessing import MinMaxScaler
from sklearn.model_selection import train_test_split

import tensorflow as tf
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, LSTM

# ------------------------------------------
# Load Dataset
# ------------------------------------------
data = pd.read_csv('Google_Stock_Price_Train.csv')

print(data.head())

# ------------------------------------------
# Data Visualization
# ------------------------------------------
data[['Open', 'High', 'Low', 'Close']].plot(figsize=(10,5))
plt.title("Stock Prices")
plt.show()

# ------------------------------------------
# Preprocessing
# ------------------------------------------
scaler = MinMaxScaler()

data_numeric = data.drop("Date", axis=1)
scaled_data = scaler.fit_transform(data_numeric)

# Use only 2 features (as in your code)
scaled_data = scaled_data[:, [1, 4]]

# ------------------------------------------
# Sequence Creation Function
# ------------------------------------------
def create_sequences(data, n_steps):
    X, y = [], []

    for i in range(len(data) - n_steps):
        X.append(data[i:i+n_steps])
        y.append(data[i+n_steps, -1])

    return np.array(X), np.array(y)

# ------------------------------------------
# Create sequences
# ------------------------------------------
n_steps = 60
X, y = create_sequences(scaled_data, n_steps)

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ------------------------------------------
# LSTM Model
# ------------------------------------------
model = Sequential([
    LSTM(64, input_shape=(n_steps, X.shape[2])),
    Dense(50, activation='relu'),
    Dense(30, activation='relu'),
    Dense(1)
])

model.compile(
    optimizer='adam',
    loss='mse',
    metrics=['mae']
)

model.summary()

# ------------------------------------------
# Train Model
# ------------------------------------------
history = model.fit(
    X_train, y_train,
    epochs=10,
    batch_size=32,
    validation_split=0.1
)

# ------------------------------------------
# Evaluation
# ------------------------------------------
loss, mae = model.evaluate(X_test, y_test)
print("Test Loss:", loss)
print("Test MAE:", mae)

# ------------------------------------------
# Prediction
# ------------------------------------------
predictions = model.predict(X_test)

# ------------------------------------------
# Plot Results
# ------------------------------------------
plt.figure(figsize=(10,6))
plt.plot(y_test, color='red')
plt.plot(predictions, color='yellow')
plt.title("Stock Price Prediction (LSTM)")
plt.xlabel("Time")
plt.ylabel("Value")
plt.legend(['Actual', 'Predicted'])
plt.show()

# ------------------------------------------
# Training Graph
# ------------------------------------------
pd.DataFrame(history.history).plot(figsize=(10,6))
plt.title("Training History")
plt.show()