from __future__ import print_function
from pathlib import Path
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tensorflow.keras.layers import Dense, Activation, Dropout, LSTM
from tensorflow.keras.models import Sequential
from datetime import datetime, timedelta
import time
import csv as CSV

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / 'data' / 'raw' / 'hourly_load_2016.csv'
OUTPUT_DIR = PROJECT_ROOT / 'data' / 'outputs'
# define a function to convert a vector of time series into a 2D matrix
def convertSeriesToMatrix(vectorSeries, sequence_length):
    matrix=[]
    for i in range(len(vectorSeries)-sequence_length+1):
        matrix.append(vectorSeries[i:i+sequence_length])
    return matrix
    
# random seed
np.random.seed(1234)
   
# load raw data
df_raw = pd.read_csv(DATA_PATH, header=None)
# numpy array
df_raw_array = df_raw.values
# daily load
list_daily_load = [df_raw_array[i,:] for i in range(0, len(df_raw)) if i % 24 == 0]
# hourly load (23 loads for each day)
list_hourly_load = [df_raw_array[i,1]/100000 for i in range(0, len(df_raw)) if i % 24 != 0]
# the length of the sequnce for predicting the future value
sequence_length = 23

# convert the vector to a 2D matrix
matrix_load = convertSeriesToMatrix(list_hourly_load, sequence_length)

# shift all data by mean
matrix_load = np.array(matrix_load)
shifted_value = matrix_load.mean()
matrix_load -= shifted_value
print ("Data  shape: ", matrix_load.shape)

# split dataset: 90% for training and 10% for testing
train_row = int(round(0.9 * matrix_load.shape[0]))
train_set = matrix_load[:train_row, :]

# shuffle the training set (but do not shuffle the test set)
np.random.shuffle(train_set)
# the training set
X_train = train_set[:, :-1]
# the last column is the true value to compute the mean-squared-error loss
y_train = train_set[:, -1] 
# the test set
X_test = matrix_load[train_row:, :-1]
y_test = matrix_load[train_row:, -1]

# the input to LSTM layer needs to have the shape of (number of samples, the dimension of each element)
X_train = np.reshape(X_train, (X_train.shape[0], X_train.shape[1], 1))
X_test = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1))

# build the model
model = Sequential()
# layer 1: LSTM
model.add(LSTM(units=100, return_sequences=True, input_shape=(X_train.shape[1], 1)))
model.add(Dropout(0.2))
# layer 2: LSTM
model.add(LSTM(units=100, return_sequences=False))
model.add(Dropout(0.2))
# layer 3: dense
# linear activation: a(x) = x
model.add(Dense(units=1, activation='linear'))
# compile the model
model.compile(loss="mse", optimizer="rmsprop")

# train the model
model.fit(X_train, y_train, batch_size=512, epochs=50, validation_split=0.05, verbose=1)

# evaluate the result
test_mse = model.evaluate(X_test, y_test, verbose=1)
print ('\nThe mean squared error (MSE) on the test data set is %.3f over %d test samples.' % (test_mse, len(y_test)))

# get the predicted values
predicted_values = model.predict(X_test)
num_test_samples = len(predicted_values)
predicted_values = np.reshape(predicted_values, (num_test_samples,1))

# plot the results
fig = plt.figure()
'''plt.plot(y_test + shifted_value)'''
plt.plot(predicted_values + shifted_value)
plt.xlabel('Hour')
plt.ylabel('Electricity load (*1e5)')
plt.show()
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
fig.savefig(OUTPUT_DIR / 'output_load_forecasting.jpg', bbox_inches='tight')

# save the result into txt file
predicted_values = np.squeeze(predicted_values)  # 将 predicted_values 转换为一维数组
#为predicted_values每一项均加上平均值
for i in range(len(predicted_values)):
    predicted_values[i] = predicted_values[i] + shifted_value
test_result = np.vstack(predicted_values)


# 从 CSV 文件中读取最后一行的时间
with open(DATA_PATH, 'r') as file:
    reader = CSV.reader(file)
    last_row = list(reader)[-1]  # 获取最后一行
    last_time_str = last_row[0]  # 时间所在的列，默认是第一列
     # 转换为时间对象
    last_time = datetime.strptime(last_time_str, "%m/%d/%Y %H:%M")
    last_time_formatted = last_time.strftime("%Y-%m-%d %H:%M:%S")
# 创建时间列
start_time = datetime.strptime(last_time_formatted, "%Y-%m-%d %H:%M:%S")  # 设置起始时间
time_column = [start_time + timedelta(hours=i) for i in range(len(predicted_values))]  # 生成时间列

# 创建二维数组 test_result
test_result = np.column_stack((time_column, predicted_values))
test_result_str = np.array(test_result, dtype='str')
# 保存结果到 CSV 文件
np.savetxt(OUTPUT_DIR / 'output_load_forecasting_result.csv', test_result_str, delimiter=',', fmt='%s')
power_csv_path = OUTPUT_DIR / 'power.csv'
np.savetxt(power_csv_path, test_result_str, delimiter=',', fmt='%s')
# 在文件第一行插入表头
with open(power_csv_path, 'r+', encoding='utf-8') as f:
    content = f.read()
    f.seek(0, 0)
    f.write('Time,Power1\n' + content)


