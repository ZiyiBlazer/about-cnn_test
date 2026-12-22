# 用卷积神经网络识别手写数字

从一张 28 × 28 的灰度图出发，看看卷积网络如何把像素转换为数字 0 到 9 的分类结果。主要示例是带中文注释的 [test_01.py](cnn_test/test_01.py)，使用 Keras 加载 MNIST。

## 运行 Python 示例

在仓库根目录执行以下命令。建议使用独立虚拟环境，并选择与 TensorFlow 兼容的 Python 版本。

~~~bash
python -m venv .venv
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
# macOS / Linux: source .venv/bin/activate
python -m pip install tensorflow keras numpy matplotlib
python cnn_test/test_01.py
~~~

首次运行时，如果本机没有 MNIST 缓存，Keras 会联网下载数据。仓库未锁定依赖版本，以上为基于脚本导入项整理的安装方法。

## 读代码时可以关注什么

1. **输入形状**：为什么灰度图片也需要一个通道维度？
2. **特征提取**：比较卷积前后特征图的大小，再观察池化如何减少空间维度。
3. **分类**：跟踪 Flatten 和 Dense，看看二维特征如何转换为类别输出。

目录中另有 [C 源文件](cnn_test/test_01.c)。上面的命令只运行 Python 示例，不需要编译 C 文件。
