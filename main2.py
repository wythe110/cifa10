# 导入必要的库
import torch  # 导入PyTorch深度学习框架
from matplotlib.lines import lineStyles  # 导入matplotlib的线条样式（代码中未实际使用）
from torch.utils.data import DataLoader  # 用于数据加载的工具类
from torchvision import datasets  # 包含常用数据集的模块
from torchvision import transforms  # 用于数据预处理的模块
from torch import nn, optim  # 导入神经网络模块和优化器模块
from matplotlib import pyplot as plt  # 用于数据可视化的matplotlib

# 导入自定义的神经网络模型
from lenet5 import Lenet5  # 导入LeNet-5模型
from resnet import ResNet18  # 导入ResNet-18模型
import numpy as np  # 导入numpy用于数值计算

def main():
    batchsz = 128  # 定义每次训练的批次大小，即每批处理128张图片

    # 加载CIFAR-10训练集并进行预处理
    cifar_train = datasets.CIFAR10(
        'cifar',  # 数据集存放路径
        True,  # 表示加载训练集
        transform=transforms.Compose([  # 数据预处理流水线
            transforms.Resize((32, 32)),  # 将图片大小调整为32x32
            transforms.ToTensor(),  # 将图片转换为Tensor格式
            transforms.Normalize(  # 数据标准化
                mean=[0.485, 0.456, 0.406],  # 均值
                std=[0.229, 0.224, 0.225]  # 标准差
            )
        ]), 
        download=True  # 如果本地没有数据集，则自动下载
    )
    # 将数据集转换为DataLoader，方便按批次加载
    cifar_train = DataLoader(cifar_train, batch_size=batchsz, shuffle=True)

    # 加载CIFAR-10测试集，预处理步骤与训练集相同
    cifar_test = datasets.CIFAR10(
        'cifar', 
        False,  # 表示加载测试集
        transform=transforms.Compose([
            transforms.Resize((32, 32)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]  # 转换为均值为0、标准差为1的分布
            )
        ]), 
        download=True
    )
    # 测试集的DataLoader
    cifar_test = DataLoader(cifar_test, batch_size=batchsz, shuffle=True)

    # 验证数据集格式
    x, label = iter(cifar_train).__next__()  # 获取一个批次的数据
    print('x:', x.shape, 'label:', label.shape)  # 打印数据形状，确认数据加载正确

    # 设置计算设备，优先使用GPU
    # device = torch.device('cpu')  # CPU设备（注释掉，默认使用GPU）
    device = torch.device('cpu')  # GPU设备，如果可用的话

    # 初始化模型并移动到指定设备
    # model = Lenet5().to(device)  # 使用LeNet-5模型（注释掉）
    model = ResNet18().to(device)  # 使用ResNet-18模型

    # 定义损失函数，使用交叉熵损失（适用于分类问题）
    criteon = nn.CrossEntropyLoss().to(device)
    # 定义优化器，使用Adam优化器，学习率为0.001
    optimizer = optim.Adam(model.parameters(), lr=1e-3)
    print(model)  # 打印模型结构

    # 用于记录训练过程中的损失和准确率
    loss_list = []  # 存储每轮的损失值
    acc_list = []   # 存储每轮的测试准确率

    # 训练500个epoch
    for epoch in range(500):
        # 设置模型为训练模式
        model.train()
        # 遍历训练集中的每个批次
        for batchidx, (x, label) in enumerate(cifar_train):
            # x的形状: [b, 3, 32, 32]，即批次大小x3通道x32x32像素
            # label的形状: [b]，即每个样本的标签
            
            # 将数据移动到指定设备（GPU或CPU）
            x, label = x.to(device), label.to(device)

            # 前向传播，得到模型输出
            logits = model(x)  # logits的形状: [b, 10]，10个类别的预测分数
            
            # 计算损失
            loss = criteon(logits, label)  # loss是一个标量tensor

            # 反向传播
            optimizer.zero_grad()  # 清空梯度
            loss.backward()        # 计算梯度
            optimizer.step()       # 更新参数

        # 打印当前epoch的损失值
        print(epoch, 'loss:', loss.item())
        loss_list.append(loss.item())  # 记录损失值

        # 测试模型性能
        model.eval()  # 设置模型为评估模式
        with torch.no_grad():  # 禁用梯度计算，节省内存和计算资源
            total_correct = 0  # 记录正确分类的样本数
            total_num = 0      # 记录总样本数
            
            # 遍历测试集中的每个批次
            for x, label in cifar_test:
                # 将数据移动到指定设备
                x, label = x.to(device), label.to(device)

                # 前向传播
                logits = model(x)  # [b, 10]
                
                # 得到预测结果，取概率最大的类别
                pred = logits.argmax(dim=1)  # [b]
                
                # 计算正确分类的样本数
                correct = torch.eq(pred, label).float().sum().item()
                total_correct += correct
                total_num += x.size(0)  # 累加总样本数

            # 计算准确率
            acc = total_correct / total_num
            print(epoch, 'test acc:', acc)
            acc_list.append(acc)  # 记录准确率

    # 绘制训练过程中的损失和准确率曲线
    x = np.arange(1, 501)  # 生成1到500的序列，代表500个epoch
    y1 = np.array(acc_list)  # 准确率数据
    y2 = np.array(loss_list)  # 损失数据
    
    # 绘制准确率曲线
    plt.plot(x, y1, label='acc')
    # 绘制损失曲线，使用虚线
    plt.plot(x, y2, label='loss', linestyle='--')
    
    # 添加图例
    plt.legend()
    # 显示图像
    plt.show()

# 如果直接运行该脚本，则执行main函数
if __name__ == '__main__':
    main()