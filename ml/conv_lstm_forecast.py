from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_PATH = PROJECT_ROOT / 'data' / 'raw' / 'household_power_consumption_days.csv'
MODEL_PATH = PROJECT_ROOT / 'models' / 'conv_lstm_model.h5'
OUTPUT_PATH = PROJECT_ROOT / 'data' / 'outputs' / 'showit.csv'

# 设置中文显示
plt.rcParams['font.sans-serif'] = ['Microsoft JhengHei']
plt.rcParams['axes.unicode_minus'] = False

import math
import sklearn.metrics as skm
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
from tensorflow.keras.layers import RepeatVector, TimeDistributed
from tensorflow.keras.layers import ConvLSTM2D
from tensorflow.keras.layers import Flatten
from tensorflow.keras.losses import Huber
from tensorflow.keras.models import load_model


def split_dataset(data):
    '''
    该函数实现以周为单位切分训练数据和测试数据
    '''
    # data为按h的耗电量统计数据，shape为(8760, 7)
    # 修改数据集的切分方式，将数据集划分为训练集和验证集和测试集和展示集，训练集275天(6600h), 验证集30天(720h), 测试集30天(720h), 展示集30天(720h)
    train, val, test, showit = data[0:6600], data[6600:7320], data[7320:8040], data[8040:8760]
    train = np.array(np.split(train, len(train) / 24))  # 将数据划分为按日为单位的数据
    val = np.array(np.split(val, len(val) / 24))
    test = np.array(np.split(test, len(test) / 24))
    showit = np.array(np.split(showit, len(showit) / 24))
    ## shape: (275, 24, 7), (30, 24, 7), (30, 24, 7)，（30 ,24, 7）
    return train, val, test, showit


def evaluate_forecasts(actual, predicted):
    '''
    该函数实现根据预期值评估一个或多个24h预测损失
    思路：统计所有单日预测的 RMSE
    '''
    scores = list()
    for i in range(actual.shape[1]):
        mse = skm.mean_squared_error(actual[:, i], predicted[:, i])
        rmse = math.sqrt(mse)
        scores.append(rmse)

    s = 0  # 计算总的 RMSE
    for row in range(actual.shape[0]):
        for col in range(actual.shape[1]):
            s += (actual[row, col] - predicted[row, col]) ** 2
    score = math.sqrt(s / (actual.shape[0] * actual.shape[1]))
    print('actual.shape[0]:{}, actual.shape[1]:{}'.format(actual.shape[0], actual.shape[1]))
    return score, scores


def summarize_scores(name, score, scores):
    s_scores = ', '.join(['%.1f' % s for s in scores])
    print('%s: [%.3f] %s\n' % (name, score, s_scores))


def sliding_window(train, sw_width=24, n_out=24, in_start=0):
    '''
    该函数实现窗口宽度为24、滑动步长为1的滑动窗口截取序列数据
    '''

    data = train.reshape((train.shape[0] * train.shape[1], train.shape[2]))  # 将以24h为单位的样本展平为以小时为单位的序列
    #train.shape[0] * train.shape[1], train.shape[2]
    X, y = [], []


    for _ in range(len(data)):
        in_end = in_start + sw_width
        out_end = in_end + n_out

        # 保证截取样本完整，最大元素索引不超过原序列索引，则截取数据；否则丢弃该样本
        if out_end < len(data):
            # 训练数据以滑动步长1截取
            train_seq = data[in_start:in_end, 0]
            train_seq = train_seq.reshape((len(train_seq), 1))
            #将train_seq调整为截取所有特征
            train_seq = np.concatenate([train_seq, data[in_start:in_end, 1:7]], axis=1)
            train_seq = train_seq.reshape((len(train_seq), 1, train_seq.shape[1]))
            X.append(train_seq)
            y.append(data[in_end:out_end, 0])
        in_start += 1# 滑动步长为1
        #打印X和y的shape
        """print('X shape:', np.array(X).shape)
        print('y shape:', np.array(y).shape)"""

    return np.array(X), np.array(y)


def conv_lstm_model(train, sw_width, n_steps, n_length, in_start=0, verbose_set=0, epochs_num=20, batch_size_set=4):
    '''
    该函数定义 Encoder-Decoder LSTM 模型
    '''

    train_x, train_y = sliding_window(train, sw_width, in_start=0)

    n_timesteps, n_features, n_outputs = train_x.shape[1], 7, train_y.shape[1]


    train_x = train_x.reshape((train_x.shape[0], n_steps, 1, n_length, n_features))
    train_y = train_y.reshape((train_y.shape[0], train_y.shape[1], 1))

    model = Sequential()
    model.add(ConvLSTM2D(filters=64, kernel_size=(1, 3), activation='relu',
                         input_shape=(n_steps, 1, n_length, n_features)))
    model.add(Flatten())
    model.add(RepeatVector(n_outputs))
    model.add(LSTM(200, activation='relu', return_sequences=True))
    model.add(TimeDistributed(Dense(100, activation='relu')))
    model.add(TimeDistributed(Dense(1)))

    # choose nn.smooth_l1_loss as loss function
    model.compile(loss=Huber(), optimizer='adam', metrics=['mape'])
    print(model.summary())

    train_x = np.array(train_x, dtype=np.float32)
    train_y = np.array(train_y, dtype=np.float32)

    model.fit(train_x, train_y, epochs=epochs_num, batch_size=batch_size_set, verbose=verbose_set)
    return model


def forecast(model, pred_seq, sw_width, n_length, n_steps):
    '''
    该函数实现对输入数据的预测
    '''
    data = np.array(pred_seq)
    data = data.reshape((data.shape[0] * data.shape[1], data.shape[2]))

    # 获取输入数据的最后24h的数据
    # 每组数据获取7个特征
    input_x = data[-sw_width:, :7]
    input_x = input_x.reshape((1, n_steps, 1, n_length, 7))


    yhat = model.predict(input_x, verbose=0)  # 预测下24h数据
    yhat = yhat[0]  # 获取预测向量
    return yhat


def evaluate_model(model, history, test, sd_width, n_length, n_steps):
    '''
    该函数实现模型评估
    '''
    history_fore = [x for x in history]
    predictions = list()  # 用于保存每周的前向验证结果；
    for i in range(len(test)):
        yhat_sequence = forecast(model, history_fore, sd_width, n_length, n_steps)  # 预测下周的数据
        predictions.append(yhat_sequence)  # 保存预测结果
        history_fore.append(test[i, :])  # 得到真实的观察结果并添加到历史中以预测下周

    predictions = np.array(predictions)  # 评估24h中每h的预测结果
    score, scores = evaluate_forecasts(test[:, :, 0], predictions)
    return score, scores


def model_plot(score, scores, hours, name):
    '''
    该函数实现绘制RMSE曲线图
    '''
    plt.figure(figsize=(8, 6), dpi=150)
    plt.plot(hours, scores, marker='o', label=name)
    plt.grid(linestyle='--', alpha=0.5)
    plt.ylabel(r'$RMSE$', size=15)
    plt.title('Conv-LSTM 模型预测结果', size=18)
    plt.legend()
    plt.show()


def plot_forecasts(name, history, model, test, sw_width, n_length, n_steps):
    '''
    history: 训练集和验证集的数据,形状为(335, 24, 7)
    该函数实现绘制测试集30天的预测结果并与真实结果30天对比
    forcast函数一次预测24h的数据
    '''
    predictions = list()
    for i in range(len(test)):
        yhat_sequence = forecast(model, history, sw_width, n_length, n_steps)
        predictions.append(yhat_sequence)
        history = np.concatenate([history, test[i].reshape(1, 24, 7)], axis=0)

    predictions = np.array(predictions)
    plt.figure(figsize=(12, 6), dpi=150)
    actual_series = test[:, :, 0].flatten()  # 展平实际数据数组，将其变为一维数组
    predicted_series = predictions[:, :, 0].flatten()  # 展平预测数据数组

    plt.plot(actual_series, label='actual', color='blue')
    plt.plot(predicted_series, label='predicted', color='red')
    plt.xlabel('时间', size=15)
    plt.ylabel('耗电量', size=15)
    plt.legend()
    plt.grid(linestyle='--', alpha=0.5)
    plt.title('Conv-LSTM 模型预测结果', size=18)

    # subplot for every fearure
    # plt.figure(figsize=(8, 6), dpi=150)
    # for i in range(7):
    #     for j in range(24):
    #         plt.plot(test[:, j, i], label='actual', color='blue')
    #         plt.plot(predictions[:, j, i], label='predicted', color='red')
    #         plt.xlabel('时间', size=15)
    #         plt.ylabel('feature{}'.format(i), size=15) # feature{i}表示第i个特征
    #         plt.legend()
    #         plt.grid(linestyle='--', alpha=0.5)
    #         plt.title('Conv-LSTM 模型预测结果', size=18)
    plt.show()


def main_run(dataset, sw_width, hours, name, in_start, verbose, epochs, batch_size, n_steps, n_length):
    '''
    主函数：数据处理、模型训练流程
    '''
    # 划分训练集和测试集
    train, val, test, showit = split_dataset(dataset.values)

    model_file_name = MODEL_PATH

    # Load the model (or train if model file does not exist)
    if model_file_name.exists():
        model = load_model(model_file_name)
        print(f'Model loaded from {model_file_name}')
    else:
        model = conv_lstm_model(train, sw_width, n_steps, n_length, in_start, verbose_set=verbose, epochs_num=epochs, batch_size_set=batch_size)
        model_file_name.parent.mkdir(parents=True, exist_ok=True)
        model.save(model_file_name)
        print(f'Model saved to {model_file_name}')

    # 计算RMSE
    score, scores = evaluate_model(model, train, val, sw_width, n_length, n_steps)
    # 打印分数
    summarize_scores(name, score, scores)
    # 绘图
    # model_plot(score, scores, hours, name)
    # 绘画test数据集的预测结果
    plot_forecasts(name, np.concatenate([train, val], axis=0), model, test, sw_width, n_length, n_steps)
    # 将showit数据集的预测结果保存为csv文件并输出到当前目录，格式为两列，第一列为时间，第二列为预测值



    predictions = list()
    history_show = np.concatenate([train, val, test], axis=0)
    for i in range(len(showit)):
        yhat_sequence = forecast(model, history_show, sw_width, n_length, n_steps)
        predictions.append(yhat_sequence)
        history_show = np.concatenate([history_show, showit[i].reshape(1, 24, 7)], axis=0)
    predictions = np.array(predictions)
    predictions = predictions.flatten()
    # 打印出predictions的shape
    print('predictions shape:', np.array(predictions).shape)
    showit = showit.flatten()
    showit = pd.DataFrame({'Time': dataset.index[-720:], 'Power1': predictions})

    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    showit.to_csv(OUTPUT_PATH, index=False)

    print(f'{OUTPUT_PATH} saved')


if __name__ == '__main__':
    dataset = pd.read_csv(DATA_PATH, header=0, encoding='latin1',
                          engine='c',
                          parse_dates=['datetime'], index_col=['datetime'])


    # days = ['sun', 'mon', 'tue', 'wed', 'thr', 'fri', 'sat']
    hours = ['0', '1', '2', '3', '4', '5', '6', '7', '8', '9', '10', '11', '12', '13', '14', '15', '16', '17', '18',
             '19', '20', '21', '22', '23']
    name = 'Conv-LSTM'

    # 定义序列的数量和长度
    '''
    n_steps：子序列划分的数量，本例为2，将48天的数据划分为两个24的子序列；
    n_length：子序列每行的元素数，即列数。
    '''
    n_steps, n_length = 2, 24

    sliding_window_width = n_length * n_steps
    input_sequence_start = 0  # 输入序列的起始索引

    epochs_num = 5
    batch_size_set = 16
    verbose_set = 1

    main_run(dataset, sliding_window_width, hours, name, input_sequence_start,
             verbose_set, epochs_num, batch_size_set, n_steps, n_length)
