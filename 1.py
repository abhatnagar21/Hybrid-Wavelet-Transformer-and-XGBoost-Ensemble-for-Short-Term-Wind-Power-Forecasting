import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error
from sklearn.linear_model import LinearRegression

import xgboost as xgb
import pywt

import torch
import torch.nn as nn

from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense, Input

# ----------------------------
# 1 Load Data
# ----------------------------

df = pd.read_excel("K_2017.xlsx")

df["Timestamp"] = pd.to_datetime(df["Timestamp"])

df = df.rename(columns={
"Wind speed t (m/s)": "wind_speed",
"Wind direction t (°)": "wind_direction",
"Power T (kW)": "power"
})

df = df.sort_values("Timestamp")

# ----------------------------
# 2 Clean Data
# ----------------------------

df = df.replace([np.inf,-np.inf],np.nan)
df = df.interpolate()
df = df.ffill()

# ----------------------------
# 3 Feature Engineering
# ----------------------------

df["hour"] = df["Timestamp"].dt.hour
df["day"] = df["Timestamp"].dt.day
df["month"] = df["Timestamp"].dt.month

df["wind_dir_sin"] = np.sin(np.deg2rad(df["wind_direction"]))
df["wind_dir_cos"] = np.cos(np.deg2rad(df["wind_direction"]))

df["wind_speed_cubed"] = df["wind_speed"]**3

df["power_lag1"] = df["power"].shift(1)
df["power_lag2"] = df["power"].shift(2)

df = df.dropna()

# ----------------------------
# 4 Wavelet Decomposition
# ----------------------------

coeffs = pywt.wavedec(df["wind_speed"],"db4",level=2)

cA,cD1,cD2 = coeffs

df["wavelet_A"] = np.interp(np.arange(len(df)),np.linspace(0,len(df)-1,len(cA)),cA)
df["wavelet_D1"] = np.interp(np.arange(len(df)),np.linspace(0,len(df)-1,len(cD1)),cD1)
df["wavelet_D2"] = np.interp(np.arange(len(df)),np.linspace(0,len(df)-1,len(cD2)),cD2)

# ----------------------------
# 5 Feature Selection
# ----------------------------

features = [
"wind_speed",
"wind_speed_cubed",
"wind_dir_sin",
"wind_dir_cos",
"hour",
"day",
"month",
"power_lag1",
"power_lag2",
"wavelet_A",
"wavelet_D1",
"wavelet_D2"
]

X = df[features]
y = df["power"]

# ----------------------------
# 6 Scaling
# ----------------------------

x_scaler = MinMaxScaler()
X_scaled = x_scaler.fit_transform(X)

y_scaler = MinMaxScaler()
y_scaled = y_scaler.fit_transform(y.values.reshape(-1,1))

split = int(len(X)*0.8)

X_train = X_scaled[:split]
X_test = X_scaled[split:]

y_train = y_scaled[:split]
y_test = y_scaled[split:]

y_train_raw = y[:split]
y_test_raw = y[split:]

# ----------------------------
# 7 XGBoost
# ----------------------------

xgb_model = xgb.XGBRegressor(
n_estimators=600,
max_depth=8,
learning_rate=0.03,
subsample=0.8,
colsample_bytree=0.8
)

xgb_model.fit(X_train,y_train_raw)

xgb_pred = xgb_model.predict(X_test)

# ----------------------------
# 8 Sequence Creation
# ----------------------------

def create_sequences(X,y,seq_len=6):

    Xs=[]
    ys=[]

    for i in range(len(X)-seq_len):
        Xs.append(X[i:i+seq_len])
        ys.append(y[i+seq_len])

    return np.array(Xs),np.array(ys)

seq_len=6

X_train_seq,y_train_seq = create_sequences(X_train,y_train)
X_test_seq,y_test_seq = create_sequences(X_test,y_test)

# ----------------------------
# 9 LSTM Model
# ----------------------------

lstm_model = Sequential([
Input(shape=(seq_len,X_train.shape[1])),
LSTM(64),
Dense(1)
])

lstm_model.compile(optimizer="adam",loss="mse")

lstm_model.fit(
X_train_seq,
y_train_seq,
epochs=40,
batch_size=64,
verbose=1
)

lstm_pred = lstm_model.predict(X_test_seq)

lstm_pred = y_scaler.inverse_transform(lstm_pred).flatten()

# ----------------------------
# 10 Transformer
# ----------------------------

class TransformerModel(nn.Module):

    def __init__(self,input_dim):

        super().__init__()

        self.attn = nn.MultiheadAttention(
        embed_dim=input_dim,
        num_heads=1,
        batch_first=True)

        self.norm = nn.LayerNorm(input_dim)

        self.fc1 = nn.Linear(input_dim,32)
        self.relu = nn.ReLU()
        self.fc2 = nn.Linear(32,1)

    def forward(self,x):

        attn_output,_ = self.attn(x,x,x)

        x = self.norm(attn_output + x)

        x = self.relu(self.fc1(x[:,-1,:]))

        return self.fc2(x)

model = TransformerModel(X_train_seq.shape[2])

criterion = nn.MSELoss()
optimizer = torch.optim.Adam(model.parameters(),lr=0.001)

X_train_torch = torch.tensor(X_train_seq,dtype=torch.float32)
y_train_torch = torch.tensor(y_train_seq,dtype=torch.float32)

for epoch in range(30):

    optimizer.zero_grad()

    out = model(X_train_torch)

    loss = criterion(out.squeeze(),y_train_torch.squeeze())

    loss.backward()

    optimizer.step()

# prediction
model.eval()

with torch.no_grad():

    X_test_torch = torch.tensor(X_test_seq,dtype=torch.float32)

    transformer_pred = model(X_test_torch).numpy()

transformer_pred = y_scaler.inverse_transform(transformer_pred).flatten()

# ----------------------------
# 11 Align Predictions
# ----------------------------

min_len = min(len(xgb_pred),len(lstm_pred),len(transformer_pred))

xgb_pred = xgb_pred[:min_len]
lstm_pred = lstm_pred[:min_len]
transformer_pred = transformer_pred[:min_len]

actual = y_test_raw.values[:min_len]

# ----------------------------
# 12 Stacking Ensemble
# ----------------------------

stack_X = np.vstack((xgb_pred,lstm_pred,transformer_pred)).T

meta = LinearRegression()

meta.fit(stack_X,actual)

final_pred = meta.predict(stack_X)

# ----------------------------
# 13 Evaluation
# ----------------------------

mae = mean_absolute_error(actual,final_pred)
rmse = np.sqrt(mean_squared_error(actual,final_pred))

mask = actual > 50

mape = np.mean(
np.abs((actual[mask]-final_pred[mask]) / actual[mask])
)*100

print("MAE:",mae)
print("RMSE:",rmse)
print("MAPE:",mape,"%")

# ----------------------------
# 14 Plot
# ----------------------------

plt.figure(figsize=(12,6))

plt.plot(actual,label="Actual")
plt.plot(final_pred,label="Predicted")

plt.legend()

plt.title("Wind Power Forecast")

plt.show()
