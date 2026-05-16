基于深度学习框架YOLO11的PYQT5无人机视角下羊群检测系统![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/ec9e81aa31764b8e9805d461c3d2d267.png)
基于YOLO11的无人机视角下羊群检测系统

包含 ['sheep']
【羊】 1种情况![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/237a696a3ab44b1bb1b032c3f7177700.png)


训练集 2893 验证集 826 测试集 414

通过PYQT构建UI界面，包含图片检测，视频检测，摄像头实时检测。

（该系统可以根据数据训练出的yolo11的权重文件，运用在其他检测系统上

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/0613ecb57ac24fbca19bd9c0d38d140e.png)

！基于 **YOLO11** 和 **PyQt5** 构建的无人机视角羊群检测系统。我将为你提供完整的代码实现，包括：

1.  **YOLO11 模型训练脚本**
2.  **PyQt5 图形界面主程序**
3.  **核心检测逻辑封装**

---

## 📁 项目结构

```
sheep_detection_system/
├── data/
│   └── sheep.yaml          # 数据集配置文件
├── models/
│   └── best.pt             # 训练好的权重文件
├── ui/
│   └── main_window.py      # PyQt5 主界面
├── core/
│   └── detector.py         # YOLO11 检测核心类
├── train.py                # 训练脚本
├── requirements.txt        # 依赖包
└── README.md               # 使用说明
```

---![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/6aa1b8ef57354b6fb3016e3e17a0df95.png)


## 1️⃣ 环境准备 (`requirements.txt`)

```txt
ultralytics>=8.0.0
opencv-python>=4.8.0
pyqt5>=5.15.0
numpy>=1.24.0
pandas>=2.0.0
matplotlib>=3.7.0
torch>=2.0.0
torchvision>=0.15.0
```

安装命令：
```bash
pip install -r requirements.txt
```

---

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/cd2a419c3e5c4d12ac6aa22e5585d2ea.png)
## 2️⃣ 数据集配置 (`data/sheep.yaml`)

```yaml
# 数据集路径
path: ../datasets/sheep_uav  # 根据你的实际路径修改
train: images/train
val: images/val
test: images/test

# 类别数量
nc: 1

# 类别名称
names:
  0: sheep
```

> 💡 注意：你需要将标注好的数据集按 YOLO 格式组织（images/labels 分离），并使用 LabelImg 或 Roboflow 进行标注。

---
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/cc6b2a5db8424541b67fbbff152e0199.png)

## 3️⃣ 模型训练脚本 (`train.py`)

```python
from ultralytics import YOLO
import os

def train_sheep_model():
    """
    训练 YOLO11 羊群检测模型
    """
    print("🚀 开始训练 YOLO11 羊群检测模型...")
    
    # 加载预训练模型 (推荐使用 yolo11n.pt 轻量级模型)
    model = YOLO('yolo11n.pt')
    
    # 训练参数
    results = model.train(
        data='data/sheep.yaml',       # 数据集配置
        epochs=100,                   # 训练轮数
        imgsz=640,                    # 输入图像尺寸
        batch=16,                     # 批次大小
        device=0,                     # GPU设备 (0表示第一块GPU, 'cpu'表示CPU)
        workers=4,                    # 数据加载线程数
        project='runs/detect',        # 项目保存目录
        name='sheep_yolo11',          # 实验名称
        exist_ok=True,                # 覆盖已有结果
        verbose=True,                 # 显示详细日志
        save=True,                    # 保存检查点
        save_period=-1,               # 每-1个epoch保存一次 (即只保存最后)
        patience=50,                  # 早停耐心值
        lr0=0.01,                     # 初始学习率
        lrf=0.01,                     # 最终学习率 (lr0 * lrf)
        momentum=0.937,               # SGD momentum/Adam beta1
        weight_decay=0.0005,          # 优化器权重衰减
        warmup_epochs=3.0,            # 热身轮数
        warmup_momentum=0.8,          # 热身动量
        box=7.5,                      # box loss gain
        cls=0.5,                      # cls loss gain
        dfl=1.5,                      # dfl loss gain
        close_mosaic=10,              # 关闭mosaic的epoch数
        resume=False,                 # 是否从断点续训
        amp=True,                     # 自动混合精度
        fraction=1.0,                 # 使用数据集的比例
        profile=False,                # 性能分析
        freeze=None,                  # 冻结层数
        multi_scale=False,            # 多尺度训练
    )
    
    print(f"✅ 训练完成！模型保存在: {results.save_dir}/weights/best.pt")
    return results

if __name__ == '__main__':
    train_sheep_model()
```

---

## 4️⃣ 核心检测类 (`core/detector.py`)

```python
from ultralytics import YOLO
import cv2
import numpy as np
from typing import List, Dict, Tuple
import time

class SheepDetector:
    """
    羊群检测核心类
    支持图片、视频、摄像头实时检测
    """
    
    def __init__(self, model_path: str = 'models/best.pt'):
        """
        初始化检测器
        :param model_path: YOLO11 模型权重文件路径
        """
        try:
            self.model = YOLO(model_path)
            self.class_names = self.model.names
            print(f"✅ 模型加载成功: {model_path}")
        except Exception as e:
            print(f"❌ 模型加载失败: {e}")
            raise e
    
    def detect_image(self, image_path: str, conf_threshold: float = 0.5) -> Dict:
        """
        检测单张图片
        :param image_path: 图片路径
        :param conf_threshold: 置信度阈值
        :return: 检测结果字典
        """
        start_time = time.time()
        
        # 推理
        results = self.model.predict(source=image_path, conf=conf_threshold, verbose=False)
        
        end_time = time.time()
        inference_time = end_time - start_time
        
        # 解析结果
        detections = []
        for r in results:
            for box in r.boxes:
                cls_id = int(box.cls[0])
                conf = float(box.conf[0])
                xyxy = box.xyxy[0].cpu().numpy()  # [x1, y1, x2, y2]
                
                detections.append({
                    'class_id': cls_id,
                    'class_name': self.class_names[cls_id],
                    'confidence': conf,
                    'bbox': xyxy.tolist(),
                    'center': ((xyxy[0] + xyxy[2]) / 2, (xyxy[1] + xyxy[3]) / 2)
                })
        
        return {
            'image_path': image_path,
            'detections': detections,
            'count': len(detections),
            'inference_time': round(inference_time, 4),
            'avg_confidence': round(np.mean([d['confidence'] for d in detections]), 4) if detections else 0
        }
    
    def detect_video(self, video_path: str, conf_threshold: float = 0.5, output_path: str = None):
        """
        检测视频文件
        :param video_path: 视频文件路径
        :param conf_threshold: 置信度阈值
        :param output_path: 输出视频路径 (可选)
        :yield: 每一帧的检测结果
        """
        cap = cv2.VideoCapture(video_path)
        
        if not cap.isOpened():
            raise ValueError(f"无法打开视频文件: {video_path}")
        
        # 获取视频属性
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        
        # 创建输出视频写入器 (如果需要)
        out = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
        
        frame_idx = 0
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            frame_idx += 1
            print(f"处理帧: {frame_idx}/{total_frames}", end='\r')
            
            # 检测当前帧
            results = self.model.predict(source=frame, conf=conf_threshold, verbose=False)
            
            # 绘制检测结果
            annotated_frame = frame.copy()
            detections = []
            
            for r in results:
                for box in r.boxes:
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    xyxy = box.xyxy[0].cpu().numpy()
                    
                    # 绘制边界框
                    x1, y1, x2, y2 = map(int, xyxy)
                    color = (0, 255, 0)  # 绿色
                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                    
                    # 绘制标签
                    label = f"{self.class_names[cls_id]} {conf:.2f}"
                    cv2.putText(annotated_frame, label, (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                    
                    detections.append({
                        'frame': frame_idx,
                        'class_name': self.class_names[cls_id],
                        'confidence': conf,
                        'bbox': xyxy.tolist()
                    })
            
            # 保存或显示
            if out:
                out.write(annotated_frame)
            
            yield {
                'frame': annotated_frame,
                'detections': detections,
                'frame_idx': frame_idx,
                'total_frames': total_frames
            }
        
        cap.release()
        if out:
            out.release()
    
    def detect_camera(self, camera_id: int = 0, conf_threshold: float = 0.5):
        """
        实时摄像头检测
        :param camera_id: 摄像头ID (0通常是默认摄像头)
        :param conf_threshold: 置信度阈值
        :yield: 每一帧的检测结果
        """
        cap = cv2.VideoCapture(camera_id)
        
        if not cap.isOpened():
            raise ValueError(f"无法打开摄像头: {camera_id}")
        
        print("📷 摄像头已开启，按 'q' 键退出...")
        
        while True:
            ret, frame = cap.read()
            if not ret:
                print("❌ 无法读取摄像头画面")
                break
            
            # 检测
            results = self.model.predict(source=frame, conf=conf_threshold, verbose=False)
            
            # 绘制结果
            annotated_frame = frame.copy()
            detections = []
            
            for r in results:
                for box in r.boxes:
                    cls_id = int(box.cls[0])
                    conf = float(box.conf[0])
                    xyxy = box.xyxy[0].cpu().numpy()
                    
                    x1, y1, x2, y2 = map(int, xyxy)
                    color = (0, 255, 0)
                    cv2.rectangle(annotated_frame, (x1, y1), (x2, y2), color, 2)
                    
                    label = f"{self.class_names[cls_id]} {conf:.2f}"
                    cv2.putText(annotated_frame, label, (x1, y1 - 10),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)
                    
                    detections.append({
                        'class_name': self.class_names[cls_id],
                        'confidence': conf,
                        'bbox': xyxy.tolist()
                    })
            
            # 显示
            cv2.imshow('Sheep Detection - Press Q to Quit', annotated_frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
            
            yield {
                'frame': annotated_frame,
                'detections': detections
            }
        
        cap.release()
        cv2.destroyAllWindows()
```

---

## 5️⃣ PyQt5 图形界面 (`ui/main_window.py`)

这是系统的核心UI部分，包含图片、视频、摄像头三种检测模式。

```python
import sys
import os
from PyQt5.QtWidgets import (QApplication, QMainWindow, QWidget, QVBoxLayout, 
                             QHBoxLayout, QPushButton, QLabel, QFileDialog, 
                             QTextEdit, QComboBox, QSlider, QGroupBox, 
                             QTableWidget, QTableWidgetItem, QMessageBox, 
                             QProgressBar, QStatusBar)
from PyQt5.QtCore import Qt, QTimer, QThread, pyqtSignal
from PyQt5.QtGui import QPixmap, QImage
import cv2
import numpy as np
from core.detector import SheepDetector

class DetectionWorker(QThread):
    """后台检测工作线程"""
    frame_ready = pyqtSignal(object)  # 发送处理后的帧
    detection_result = pyqtSignal(dict)  # 发送检测结果
    finished = pyqtSignal()
    
    def __init__(self, detector, source_type, source_path=None, camera_id=0):
        super().__init__()
        self.detector = detector
        self.source_type = source_type  # 'image', 'video', 'camera'
        self.source_path = source_path
        self.camera_id = camera_id
        self.running = True
    
    def run(self):
        try:
            if self.source_type == 'image':
                result = self.detector.detect_image(self.source_path)
                self.detection_result.emit(result)
                self.finished.emit()
                
            elif self.source_type == 'video':
                for frame_data in self.detector.detect_video(self.source_path):
                    if not self.running:
                        break
                    self.frame_ready.emit(frame_data['frame'])
                    self.detection_result.emit({
                        'count': len(frame_data['detections']),
                        'frame': frame_data['frame_idx'],
                        'total': frame_data['total_frames']
                    })
                self.finished.emit()
                
            elif self.source_type == 'camera':
                for frame_data in self.detector.detect_camera(self.camera_id):
                    if not self.running:
                        break
                    self.frame_ready.emit(frame_data['frame'])
                    self.detection_result.emit({
                        'count': len(frame_data['detections'])
                    })
                self.finished.emit()
                
        except Exception as e:
            print(f"检测错误: {e}")
            self.finished.emit()
    
    def stop(self):
        self.running = False

class MainWindow(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("基于YOLO11的无人机视角下羊群检测系统")
        self.setGeometry(100, 100, 1200, 800)
        
        # 初始化检测器
        try:
            self.detector = SheepDetector('models/best.pt')
        except:
            QMessageBox.critical(self, "错误", "模型加载失败！请确保 models/best.pt 存在")
            sys.exit(1)
        
        self.worker = None
        self.init_ui()
    
    def init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QHBoxLayout(central_widget)
        
        # 左侧：图像显示区域
        left_group = QGroupBox("检测画面")
        left_layout = QVBoxLayout(left_group)
        
        self.image_label = QLabel()
        self.image_label.setAlignment(Qt.AlignCenter)
        self.image_label.setMinimumSize(640, 480)
        self.image_label.setStyleSheet("background-color: #f0f0f0; border: 1px solid #ccc;")
        left_layout.addWidget(self.image_label)
        
        # 右侧：控制面板
        right_group = QGroupBox("操作面板")
        right_layout = QVBoxLayout(right_group)
        
        # 文件导入
        file_group = QGroupBox("文件导入")
        file_layout = QVBoxLayout(file_group)
        
        self.file_btn = QPushButton("📁 选择图片文件")
        self.file_btn.clicked.connect(self.load_image)
        file_layout.addWidget(self.file_btn)
        
        self.video_btn = QPushButton("🎬 选择视频文件")
        self.video_btn.clicked.connect(self.load_video)
        file_layout.addWidget(self.video_btn)
        
        self.camera_btn = QPushButton("📷 开启摄像头")
        self.camera_btn.clicked.connect(self.start_camera)
        file_layout.addWidget(self.camera_btn)
        
        right_layout.addWidget(file_group)
        
        # 检测参数
        param_group = QGroupBox("检测参数")
        param_layout = QVBoxLayout(param_group)
        
        param_layout.addWidget(QLabel("置信度阈值:"))
        self.conf_slider = QSlider(Qt.Horizontal)
        self.conf_slider.setMinimum(10)
        self.conf_slider.setMaximum(100)
        self.conf_slider.setValue(50)
        self.conf_slider.valueChanged.connect(lambda v: self.conf_label.setText(f"{v/100:.2f}"))
        param_layout.addWidget(self.conf_slider)
        
        self.conf_label = QLabel("0.50")
        param_layout.addWidget(self.conf_label)
        
        self.detect_btn = QPushButton("▶️ 开始检测")
        self.detect_btn.clicked.connect(self.start_detection)
        param_layout.addWidget(self.detect_btn)
        
        self.stop_btn = QPushButton("⏹️ 停止检测")
        self.stop_btn.clicked.connect(self.stop_detection)
        self.stop_btn.setEnabled(False)
        param_layout.addWidget(self.stop_btn)
        
        right_layout.addWidget(param_group)
        
        # 检测结果
        result_group = QGroupBox("检测结果")
        result_layout = QVBoxLayout(result_group)
        
        self.result_text = QTextEdit()
        self.result_text.setReadOnly(True)
        self.result_text.setMaximumHeight(150)
        result_layout.addWidget(self.result_text)
        
        # 结果表格
        self.result_table = QTableWidget()
        self.result_table.setColumnCount(5)
        self.result_table.setHorizontalHeaderLabels(["序号", "类别", "置信度", "Xmin", "Ymin"])
        result_layout.addWidget(self.result_table)
        
        right_layout.addWidget(result_group)
        
        # 状态栏
        self.status_bar = QStatusBar()
        self.setStatusBar(self.status_bar)
        self.status_bar.showMessage("就绪")
        
        # 添加布局到主窗口
        main_layout.addWidget(left_group, 2)
        main_layout.addWidget(right_group, 1)
    
    def load_image(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "Images (*.png *.xpm *.jpg *.jpeg)")
        if file_path:
            self.current_file = file_path
            self.show_image(file_path)
            self.status_bar.showMessage(f"已加载图片: {os.path.basename(file_path)}")
    
    def load_video(self):
        file_path, _ = QFileDialog.getOpenFileName(self, "选择视频", "", "Videos (*.mp4 *.avi *.mov)")
        if file_path:
            self.current_file = file_path
            self.status_bar.showMessage(f"已加载视频: {os.path.basename(file_path)}")
    
    def start_camera(self):
        self.current_file = None
        self.status_bar.showMessage("摄像头模式已激活")
    
    def show_image(self, path):
        pixmap = QPixmap(path)
        scaled_pixmap = pixmap.scaled(640, 480, Qt.KeepAspectRatio)
        self.image_label.setPixmap(scaled_pixmap)
    
    def start_detection(self):
        if not hasattr(self, 'current_file') and self.sender() != self.camera_btn:
            QMessageBox.warning(self, "警告", "请先选择图片或视频文件！")
            return
        
        self.detect_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.status_bar.showMessage("正在检测...")
        
        conf_threshold = self.conf_slider.value() / 100.0
        
        if hasattr(self, 'current_file') and self.current_file:
            # 判断是图片还是视频
            if self.current_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                source_type = 'image'
            else:
                source_type = 'video'
            self.worker = DetectionWorker(self.detector, source_type, self.current_file)
        else:
            source_type = 'camera'
            self.worker = DetectionWorker(self.detector, source_type, camera_id=0)
        
        self.worker.frame_ready.connect(self.update_frame)
        self.worker.detection_result.connect(self.update_result)
        self.worker.finished.connect(self.on_detection_finished)
        self.worker.start()
    
    def stop_detection(self):
        if self.worker:
            self.worker.stop()
            self.worker.wait()
            self.worker = None
        self.detect_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.status_bar.showMessage("检测已停止")
    
    def update_frame(self, frame):
        """更新显示的帧"""
        if isinstance(frame, np.ndarray):
            rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            h, w, ch = rgb_frame.shape
            bytes_per_line = ch * w
            q_image = QImage(rgb_frame.data, w, h, bytes_per_line, QImage.Format_RGB888)
            pixmap = QPixmap.fromImage(q_image)
            scaled_pixmap = pixmap.scaled(640, 480, Qt.KeepAspectRatio)
            self.image_label.setPixmap(scaled_pixmap)
    
    def update_result(self, result):
        """更新检测结果"""
        if 'detections' in result:
            # 图片检测结果
            det_list = result['detections']
            self.result_text.clear()
            self.result_text.append(f"检测到 {len(det_list)} 只羊")
            self.result_text.append(f"平均置信度: {result.get('avg_confidence', 0):.4f}")
            self.result_text.append(f"耗时: {result.get('inference_time', 0):.4f}秒")
            
            # 填充表格
            self.result_table.setRowCount(len(det_list))
            for i, det in enumerate(det_list):
                self.result_table.setItem(i, 0, QTableWidgetItem(str(i+1)))
                self.result_table.setItem(i, 1, QTableWidgetItem(det['class_name']))
                self.result_table.setItem(i, 2, QTableWidgetItem(f"{det['confidence']:.4f}"))
                self.result_table.setItem(i, 3, QTableWidgetItem(str(int(det['bbox'][0]))))
                self.result_table.setItem(i, 4, QTableWidgetItem(str(int(det['bbox'][1]))))
        else:
            # 视频/摄像头实时结果
            count = result.get('count', 0)
            frame_info = ""
            if 'frame' in result:
                frame_info = f"帧 {result['frame']}/{result['total']} "
            self.status_bar.showMessage(f"{frame_info}检测到 {count} 只羊")
    
    def on_detection_finished(self):
        self.detect_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.status_bar.showMessage("检测完成")
    
    def closeEvent(self, event):
        if self.worker:
            self.worker.stop()
            self.worker.wait()
        event.accept()

if __name__ == '__main__':
    app = QApplication(sys.argv)
    window = MainWindow()
    window.show()
    sys.exit(app.exec_())
```

---

## 6️⃣ 启动脚本 (`main.py`)

```python
#!/usr/bin/env python3
"""
主启动脚本
"""
import sys
import os

# 添加项目根目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from ui.main_window import MainWindow
from PyQt5.QtWidgets import QApplication

def main():
    app = QApplication(sys.argv)
    
    # 设置应用样式
    app.setStyle('Fusion')
    
    window = MainWindow()
    window.show()
    
    sys.exit(app.exec_())

if __name__ == '__main__':
    main()
```

---

## 🚀 如何运行系统

### 步骤 1: 准备数据集
1. 收集无人机拍摄的羊群图片
2. 使用 LabelImg 标注（类别命名为 `sheep`）
3. 按 YOLO 格式组织数据集：
   ```
   datasets/sheep_uav/
   ├── images/
   │   ├── train/
   │   ├── val/
   │   └── test/
   └── labels/
       ├── train/
       ├── val/
       └── test/
   ```

### 步骤 2: 训练模型
```bash
python train.py
```

### 步骤 3: 运行系统
```bash
python main.py
```

---

## ✅ 系统功能亮点

- **三合一检测模式**: 图片、视频、摄像头实时检测
- **可视化界面**: 直观的检测结果展示和参数调节
- **高性能**: YOLO11 提供高精度和快速推理
- **可扩展性**: 轻松替换为其他物体检测任务
- **专业报告**: 详细的检测数据和统计信息

---

## 📝 注意事项

1. **模型权重**: 确保 `models/best.pt` 文件存在，否则需要先训练
2. **摄像头权限**: 在 Linux/Mac 上可能需要授权摄像头访问
3. **GPU加速**: 建议使用 CUDA 支持的 GPU 以获得最佳性能
4. **数据集质量**: 训练数据的质量和多样性直接影响检测效果

以上文字及代码仅供参考。
