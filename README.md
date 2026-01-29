# ArcGIS与深度学习模型集成检测系统

## 项目概述

本项目是一个将YOLO系列深度学习模型无缝集成到ArcGIS Pro环境中的工具系统，实现对遥感影像的自动化目标检测与空间数据分析。通过客户端/服务端（C/S）架构设计，解决了ArcGIS环境与深度学习环境隔离的技术难题。

### 核心功能

- 基于YOLOv8/YOLOv11模型的遥感影像目标检测
- 与ArcGIS Pro无缝集成，提供可视化操作界面
- 自动将检测结果转换为可进行空间分析的要素类
- 支持多种输出格式，包括要素类和标注图像
- 高性能推理，充分发挥GPU计算能力

## 技术架构

### 系统分层

| 层级 | 核心技术/工具 | 版本/说明 | 在项目中的角色 |
|------|----------------|-----------|---------------|
| 深度学习侧 | YOLOv8/YOLOv11 | 模型架构 | 负责目标检测的核心算法 |
| | Python 3.8+ | 主要编程语言 | 模型训练、服务端和客户端逻辑 |
| | ONNX Runtime GPU版 | 模型推理引擎 | 实现高性能跨平台部署 |
| | Flask | 轻量级Web框架 | 用于构建RESTful API服务端 |
| | OpenCV 4.x | 图像处理库 | 预处理、后处理、可视化 |
| GIS与客户端侧 | ArcGIS Pro | 2.9+ | 核心GIS平台，提供空间数据管理和可视化界面 |
| | ArcPy | ArcGIS的Python站点包 | 用于自动化地理处理脚本 |
| | Python Standard Library | 标准库 | 用于HTTP请求、数据编码等 |

### 架构设计

采用C/S架构设计：
- **客户端**：ArcGIS Pro中的Python工具箱（.pyt文件），负责空间数据管理和用户交互
- **服务端**：独立部署的Flask API服务，负责模型推理和图像处理
- **通信方式**：HTTP协议，使用Base64编码传输图像数据

## 项目结构

```
├── arcgis_toolbox/           # ArcGIS工具箱文件
│   ├── NWPU YOLOv11_Service.pyt     # YOLOv11模型服务客户端
│   ├── NWPU YOLOv8_Service.pyt       # YOLOv8模型服务客户端
│   ├── NWPU YOLOv8_Service - 副本.py # 备份文件
│   └── NWPU YOLOv8_Service_v2.pyt    # 版本2的YOLOv8服务客户端
├── test_scripts/             # 测试脚本
│   ├── test.py               # 测试文件1
│   ├── test2.py              # 测试文件2
│   ├── test3.py              # 测试文件3
│   └── test4.py              # 测试文件4
├── auxiliary_scripts/        # 辅助脚本
│   ├── 1-2.py                # 辅助脚本1
│   ├── 1_1.py                # 辅助脚本2
│   ├── 5.py                  # 辅助脚本3
│   ├── deepseek_python_20251014_9ae80d.py # 深度搜索相关脚本
│   ├── 官方.py                # 官方示例脚本
│   └── 数据筛选.py             # 数据筛选脚本
├── documentation/            # 文档
│   └── 项目总结.txt            # 项目总结文档
├── NWPU YOLOv8_Service.pyt.xml        # 配置文件
├── NWPU YOLOv8_Service.NWPURasterDetection.pyt.xml # 配置文件
├── NWPU YOLOv8_Service.NWPUServiceDetection.pyt.xml # 配置文件
├── NWPU YOLOv8_Service.txt            # 配置文件
├── NWPU YOLOv8_Service_v2.NWPURasterDetection.pyt.xml # 配置文件
├── NWPU YOLOv8_Service_v2.NWPUServiceDetection.pyt.xml # 配置文件
├── NWPU YOLOv8_Service_v2.pyt.xml    # 配置文件
└── README.md                 # 项目说明文档
```

## 安装与使用

### 前提条件

1. **ArcGIS Pro 2.9+**：安装并配置ArcGIS Pro环境
2. **Python 3.8+**：用于运行服务端
3. **CUDA环境**：支持GPU加速（推荐）
4. **依赖库**：
   - 服务端：Flask, OpenCV, ONNX Runtime, NumPy
   - 客户端：ArcPy, NumPy, requests

### 安装步骤

1. **服务端部署**：
   - 克隆或下载项目代码
   - 安装服务端依赖：`pip install flask opencv-python onnxruntime-gpu numpy`
   - 启动Flask服务：`python server.py`（服务端脚本需单独准备）

2. **客户端配置**：
   - 将`arcgis_toolbox`文件夹中的.pyt文件复制到ArcGIS Pro的工具箱目录
   - 在ArcGIS Pro中添加工具箱

### 使用方法

1. **启动服务端**：确保YOLO模型推理服务正在运行

2. **在ArcGIS Pro中使用**：
   - 打开ArcGIS Pro，在工具箱中找到"NWPU VHR-10 Service Detection"
   - 填写参数：
     - 输入栅格图像：选择要检测的遥感影像
     - 服务URL：默认为`http://localhost:5000/predict`
     - 输出要素：指定检测结果保存位置
     - 置信度阈值：过滤低置信度检测结果
     - IoU阈值：非极大值抑制阈值
     - 输出标注图像（可选）：保存带检测框的图像
   - 点击"运行"开始检测

3. **查看结果**：
   - 检测完成后，结果会保存为要素类
   - 可在ArcGIS Pro中对结果进行空间分析和可视化

## 主要工具说明

### 1. NWPU VHR-10 Service Detection

- **功能**：通过HTTP服务调用YOLO模型进行目标检测，并生成要素类
- **适用场景**：需要将检测结果用于空间分析的情况
- **输出**：包含检测目标位置、类别、置信度等信息的要素类

### 2. NWPU VHR-10 Raster Detection

- **功能**：仅生成标注后的栅格图像，不创建要素类
- **适用场景**：快速可视化检测结果，不需要空间分析
- **输出**：带检测框和类别标签的图像文件

## 注意事项

1. **服务端配置**：
   - 确保服务端脚本中的模型路径正确配置
   - 服务端需要有足够的内存和GPU资源处理图像

2. **图像格式**：
   - 支持的图像格式：TIFF, JPEG, PNG, BMP等
   - 大尺寸图像可能会导致内存不足，建议适当调整图像大小

3. **坐标系统**：
   - 当前版本使用WGS84坐标系统(4326)
   - 对于其他坐标系统的影像，可能需要进行坐标转换

4. **性能优化**：
   - 对于大批量图像处理，建议使用批处理模式
   - 调整置信度阈值可以平衡检测精度和召回率

## 故障排查

### 常见问题

1. **服务调用失败**：
   - 检查服务端是否正常运行
   - 验证服务URL是否正确
   - 确认网络连接正常

2. **检测结果为空**：
   - 检查图像是否清晰可见
   - 尝试降低置信度阈值
   - 确认模型是否支持当前图像中的目标类型

3. **坐标偏移**：
   - 检查图像预处理步骤是否正确
   - 确认坐标转换计算是否准确

## 未来优化方向

1. **容器化部署**：
   - 使用Docker容器化封装服务端环境，实现一键部署

2. **性能优化**：
   - 支持大尺寸遥感影像自动切片和批量推理
   - 实现模型量化，提高推理速度

3. **功能扩展**：
   - 支持视频流或大规模影像库的连续处理
   - 加入任务队列管理功能
   - 集成更多深度学习模型

4. **用户体验**：
   - 提供更直观的参数调整界面
   - 增加模型选择和配置选项

5. **文档完善**：
   - 编写详细的开发文档和API参考
   - 提供更多使用示例和教程

## 许可证

本项目采用MIT许可证，详见LICENSE文件。

## 联系方式

如有问题或建议，欢迎联系项目维护者。

---

**版本信息**：v1.0.0
**最后更新**：2026-01-29
