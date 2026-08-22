# -*- coding: utf-8 -*-
"""
Fashion-MNIST 图像分类：DNN vs CNN 对比实验

基于 TensorFlow/Keras 在 Fashion-MNIST 数据集（10类服装图像）上实现
全连接网络（DNN）与卷积神经网络（CNN）两种模型，并对比二者性能。

运行环境：
- Python 3.x
- TensorFlow >= 2.x
- numpy, matplotlib, scikit-learn, seaborn

运行方式：
    python fashion_mnist_dnn_cnn.py

结果：
- CNN 测试准确率约 91.53%，较 DNN 高 3.28 个百分点
"""

import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt
from sklearn.metrics import confusion_matrix, classification_report
import seaborn as sns

# ========== 1. 加载数据集 ==========
# TensorFlow 内置的 fashion_mnist 数据集：60000 张训练图 + 10000 张测试图，28x28 灰度
(x_train, y_train), (x_test, y_test) = tf.keras.datasets.fashion_mnist.load_data()
print(f"训练集形状: {x_train.shape}")  # (60000, 28, 28)
print(f"训练集标签数: {len(y_train)}")  # 60000
print(f"测试集形状: {x_test.shape}")    # (10000, 28, 28)
print(f"测试集标签数: {len(y_test)}")    # 10000
print(f"像素值范围: [{x_train.min()}, {x_train.max()}]")

# ========== 2. 数据预处理：归一化 ==========
# 像素值除以 255，映射到 [0,1] 区间，加快收敛并提高训练稳定性
x_train = x_train / 255.0
x_test = x_test / 255.0

# 标签不需要 one-hot 编码：sparse_categorical_crossentropy 直接接受整数标签

# ========== 3. 数据可视化 ==========
class_names = ['T-shirt/top', 'Trouser', 'Pullover', 'Dress', 'Coat',
               'Sandal', 'Shirt', 'Sneaker', 'Bag', 'Ankle boot']

plt.figure(figsize=(10, 10))
for i in range(9):
    plt.subplot(3, 3, i + 1)
    plt.xticks([])
    plt.yticks([])
    plt.grid(False)
    plt.imshow(x_train[i], cmap='gray')
    plt.xlabel(class_names[y_train[i]])
plt.suptitle('Fashion-MNIST数据集样本示例', fontsize=14)
plt.tight_layout()
plt.show()

# ========== 4. 模型构建 ==========

# ---------- 模型一：全连接神经网络（DNN） ----------
def build_dnn_model():
    model = tf.keras.Sequential([
        tf.keras.layers.Flatten(input_shape=(28, 28)),      # 输入层：展平
        tf.keras.layers.Dense(128, activation='relu'),      # 隐藏层1
        tf.keras.layers.Dropout(0.2),                       # Dropout层
        tf.keras.layers.Dense(64, activation='relu'),       # 隐藏层2
        tf.keras.layers.Dense(10, activation='softmax')     # 输出层：10类分类
    ])
    return model


# ---------- 模型二：卷积神经网络（CNN） ----------
def build_cnn_model():
    model = tf.keras.Sequential([
        # 第一个卷积块
        tf.keras.layers.Conv2D(32, (3, 3), activation='relu', padding='same',
                                input_shape=(28, 28, 1)),
        tf.keras.layers.MaxPooling2D((2, 2)),
        # 第二个卷积块
        tf.keras.layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
        tf.keras.layers.MaxPooling2D((2, 2)),
        # BatchNormalization 加速收敛
        tf.keras.layers.BatchNormalization(),
        # 分类部分
        tf.keras.layers.Flatten(),
        tf.keras.layers.Dense(128, activation='relu'),
        tf.keras.layers.Dropout(0.5),
        tf.keras.layers.Dense(10, activation='softmax')
    ])
    return model


# ========== 5. 编译模型 ==========
# 编译 DNN 模型
dnn_model = build_dnn_model()
dnn_model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

# 编译 CNN 模型
cnn_model = build_cnn_model()
cnn_model.compile(optimizer='adam',
                  loss='sparse_categorical_crossentropy',
                  metrics=['accuracy'])

print("\n卷积神经网络（CNN）模型结构：")
cnn_model.summary()

# ========== 6. 训练模型 ==========
EPOCHS = 10
BATCH_SIZE = 32

# ---------- 训练 DNN 模型 ----------
print("训练全连接神经网络模型...")
dnn_history = dnn_model.fit(
    x_train, y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_split=0.2,        # 20%训练数据用于验证
    verbose=1
)

# ---------- 为 CNN 模型准备数据（添加通道维度）----------
x_train_cnn = x_train.reshape(-1, 28, 28, 1)
x_test_cnn = x_test.reshape(-1, 28, 28, 1)

# ---------- 训练 CNN 模型 ----------
print("训练卷积神经网络模型...")
cnn_history = cnn_model.fit(
    x_train_cnn, y_train,
    epochs=EPOCHS,
    batch_size=BATCH_SIZE,
    validation_split=0.2,
    verbose=1
)

# ========== 7. 训练曲线可视化 ==========
# 先设置中文字体
plt.rcParams['font.sans-serif'] = ['SimHei']        # Windows
plt.rcParams['axes.unicode_minus'] = False          # 解决负号显示问题

fig, axes = plt.subplots(1, 2, figsize=(12, 4))

# 准确率曲线
axes[0].plot(dnn_history.history['accuracy'], label='DNN Train')
axes[0].plot(dnn_history.history['val_accuracy'], label='DNN Val')
axes[0].plot(cnn_history.history['accuracy'], label='CNN Train')
axes[0].plot(cnn_history.history['val_accuracy'], label='CNN Val')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Accuracy')
axes[0].set_title('模型准确率随训练轮次的变化')
axes[0].legend()

# 损失曲线
axes[1].plot(dnn_history.history['loss'], label='DNN Train')
axes[1].plot(dnn_history.history['val_loss'], label='DNN Val')
axes[1].plot(cnn_history.history['loss'], label='CNN Train')
axes[1].plot(cnn_history.history['val_loss'], label='CNN Val')
axes[1].set_xlabel('Epoch')
axes[1].set_ylabel('Loss')
axes[1].set_title('模型损失随训练轮次的变化')
axes[1].legend()

plt.tight_layout()
plt.show()

# ========== 8. 测试集评估 ==========
# 评估 DNN 模型
dnn_test_loss, dnn_test_acc = dnn_model.evaluate(x_test, y_test, verbose=0)
print(f"DNN模型测试准确率: {dnn_test_acc:.4f} ({dnn_test_acc*100:.2f}%)")
print(f"DNN模型测试损失: {dnn_test_loss:.4f}")

# 评估 CNN 模型
cnn_test_loss, cnn_test_acc = cnn_model.evaluate(x_test_cnn, y_test, verbose=0)
print(f"CNN模型测试准确率: {cnn_test_acc:.4f} ({cnn_test_acc*100:.2f}%)")
print(f"CNN模型测试损失: {cnn_test_loss:.4f}")

# ========== 9. 随机样本预测展示 ==========
num_images = 10
random_indices = np.random.choice(len(x_test), num_images, replace=False)
plt.figure(figsize=(15, 6))
for i, idx in enumerate(random_indices):
    # 图像处理
    img = x_test[idx]
    img_cnn = img.reshape(1, 28, 28, 1)
    # 模型预测
    predictions = cnn_model.predict(img_cnn, verbose=0)
    predicted_class = np.argmax(predictions[0])
    confidence = np.max(predictions[0])
    # 显示图像
    plt.subplot(2, 5, i + 1)
    plt.xticks([])
    plt.yticks([])
    plt.grid(False)
    plt.imshow(img, cmap='gray')
    # 设置标题（正确则绿色，错误则红色）
    true_label = class_names[y_test[idx]]
    pred_label = class_names[predicted_class]
    title_color = 'green' if predicted_class == y_test[idx] else 'red'
    plt.xlabel(f'True: {true_label}\nPred: {pred_label} ({confidence:.2f})',
               color=title_color)
plt.suptitle('CNN模型预测结果（绿色：正确预测，红色：错误预测）', fontsize=14)
plt.tight_layout()
plt.show()

# ========== 10. 混淆矩阵与分类报告 ==========
# 获取预测结果
y_pred = cnn_model.predict(x_test_cnn)
y_pred_classes = np.argmax(y_pred, axis=1)

# 计算混淆矩阵
cm = confusion_matrix(y_test, y_pred_classes)

# 绘制混淆矩阵图
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=class_names, yticklabels=class_names)
plt.xlabel('预测标签')
plt.ylabel('真实标签')
plt.title('CNN模型混淆矩阵')
plt.show()

# 打印分类报告
print("\n分类报告：")
print(classification_report(y_test, y_pred_classes, target_names=class_names))
