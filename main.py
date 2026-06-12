import sys
import os

# 设置项目根目录
project_root = os.path.dirname(__file__)
sys.path.insert(0, project_root)

from PyQt5.QtWidgets import (
    QApplication, QMainWindow, QWidget, QVBoxLayout, QHBoxLayout, QTabWidget,
    QPushButton, QLabel, QLineEdit, QSpinBox, QDoubleSpinBox,
    QComboBox, QCheckBox, QFileDialog, QSlider, QGroupBox,
    QMessageBox, QProgressBar, QGridLayout
)
from PyQt5.QtGui import QPixmap
from PyQt5.QtCore import Qt, QThread, pyqtSignal

from engines.adain_engine import AdaINEngine
from engines.dualstylegan_engine import DualStyleGANEngine
from engines.model_manager import ModelManager


class ProcessingThread(QThread):
    progress = pyqtSignal(int)
    finished = pyqtSignal(bool, str, str)
    error = pyqtSignal(str)
    
    def __init__(self, engine, mode, **kwargs):
        super().__init__()
        self.engine = engine
        self.mode = mode
        self.kwargs = kwargs
    
    def run(self):
        try:
            if self.mode == 'adain_single':
                self.progress.emit(10)
                success, message, output_path = self.engine.process(
                    self.kwargs['content_path'],
                    self.kwargs['style_path'],
                    self.kwargs['output_path'],
                    self.kwargs['content_size'],
                    self.kwargs['style_size'],
                    self.kwargs['alpha'],
                    self.kwargs['crop'],
                    self.kwargs['preserve_color']
                )
                self.progress.emit(100)
                self.finished.emit(success, message, output_path)
            elif self.mode == 'adain_batch':
                content_dir = self.kwargs['content_dir']
                style_path = self.kwargs['style_path']
                output_dir = self.kwargs['output_path']
                content_size = self.kwargs['content_size']
                style_size = self.kwargs['style_size']
                alpha = self.kwargs['alpha']
                crop = self.kwargs['crop']
                preserve_color = self.kwargs['preserve_color']
                
                # 获取所有图片文件
                image_extensions = ('.jpg', '.jpeg', '.png', '.bmp')
                content_files = [f for f in os.listdir(content_dir) 
                               if f.lower().endswith(image_extensions)]
                
                if not content_files:
                    self.finished.emit(False, "内容目录中没有找到图片文件", "")
                    return
                
                total_files = len(content_files)
                processed_count = 0
                
                for content_file in content_files:
                    content_path = os.path.join(content_dir, content_file)
                    content_name = os.path.splitext(content_file)[0]
                    style_name = os.path.splitext(os.path.basename(style_path))[0]
                    output_file = os.path.join(output_dir, f"{content_name}_stylized_{style_name}.jpg")
                    
                    try:
                        success, message, _ = self.engine.process(
                            content_path, style_path, output_file,
                            content_size, style_size, alpha, crop, preserve_color
                        )
                        if not success:
                            print(f"处理失败 {content_file}: {message}")
                    except Exception as e:
                        print(f"处理失败 {content_file}: {str(e)}")
                    
                    processed_count += 1
                    progress = int(10 + (processed_count / total_files) * 90)
                    self.progress.emit(progress)
                
                self.progress.emit(100)
                self.finished.emit(True, f"批量处理完成！共处理 {total_files} 张图片", output_dir)
            elif self.mode == 'dualstylegan':
                self.progress.emit(10)
                success, message, output_path = self.engine.process(
                    self.kwargs['content_path'],
                    self.kwargs['style_type'],
                    self.kwargs['style_id'],
                    self.kwargs['output_path'],
                    self.kwargs['truncation'],
                    self.kwargs['weight'],
                    self.kwargs['preserve_color']
                )
                self.progress.emit(100)
                self.finished.emit(success, message, output_path)
        except Exception as e:
            import traceback
            self.error.emit(str(e) + "\n" + traceback.format_exc())


class StyleTransferGUI(QMainWindow):
    def __init__(self):
        super().__init__()
        self.setWindowTitle("图像风格迁移系统")
        self.setGeometry(100, 100, 1200, 700)
        
        # 初始化引擎
        self.adain_engine = AdaINEngine()
        self.dualstylegan_engine = DualStyleGANEngine()
        self.model_manager = ModelManager()
        
        self.init_ui()
    
    def init_ui(self):
        central_widget = QWidget()
        self.setCentralWidget(central_widget)
        main_layout = QVBoxLayout(central_widget)
        
        # 创建标签页
        tab_widget = QTabWidget()
        
        # AdaIN 单张风格迁移
        adain_single_tab = self.create_adain_single_tab()
        tab_widget.addTab(adain_single_tab, "单张风格迁移")
        
        # AdaIN 批量风格迁移
        adain_batch_tab = self.create_adain_batch_tab()
        tab_widget.addTab(adain_batch_tab, "批量风格迁移")
        
        # DualStyleGAN - 专注人像风格迁移
        dualstylegan_tab = self.create_dualstylegan_tab()
        tab_widget.addTab(dualstylegan_tab, "专注人像风格迁移")
        
        # 模型管理
        model_manager_tab = self.create_model_manager_tab()
        tab_widget.addTab(model_manager_tab, "模型管理")
        
        main_layout.addWidget(tab_widget)
    
    def create_adain_single_tab(self):
        """创建单张风格迁移标签页"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # 内容图片选择
        content_group = QGroupBox("内容图片")
        content_layout = QHBoxLayout(content_group)
        self.adain_single_content_edit = QLineEdit()
        self.adain_single_content_edit.setPlaceholderText("选择内容图片路径")
        content_btn = QPushButton("浏览...")
        content_btn.clicked.connect(lambda: self.select_image(self.adain_single_content_edit, self.adain_single_content_label))
        content_layout.addWidget(self.adain_single_content_edit)
        content_layout.addWidget(content_btn)
        layout.addWidget(content_group)
        
        # 风格图片选择
        style_group = QGroupBox("风格图片")
        style_layout = QHBoxLayout(style_group)
        self.adain_single_style_edit = QLineEdit()
        self.adain_single_style_edit.setPlaceholderText("选择风格图片路径")
        style_btn = QPushButton("浏览...")
        style_btn.clicked.connect(lambda: self.select_image(self.adain_single_style_edit, self.adain_single_style_label))
        style_layout.addWidget(self.adain_single_style_edit)
        style_layout.addWidget(style_btn)
        layout.addWidget(style_group)
        
        # 参数设置
        param_group = QGroupBox("参数设置")
        param_layout = QGridLayout(param_group)
        
        # Alpha参数
        param_layout.addWidget(QLabel("Alpha (风格强度):"), 0, 0)
        self.adain_single_alpha_spinbox = QDoubleSpinBox()
        self.adain_single_alpha_spinbox.setRange(0.0, 1.0)
        self.adain_single_alpha_spinbox.setValue(1.0)
        self.adain_single_alpha_spinbox.setSingleStep(0.1)
        param_layout.addWidget(self.adain_single_alpha_spinbox, 0, 1)
        
        # 内容图片尺寸
        param_layout.addWidget(QLabel("内容图片尺寸:"), 1, 0)
        self.adain_single_content_size_spinbox = QSpinBox()
        self.adain_single_content_size_spinbox.setRange(0, 2048)
        self.adain_single_content_size_spinbox.setValue(512)
        param_layout.addWidget(self.adain_single_content_size_spinbox, 1, 1)
        
        # 风格图片尺寸
        param_layout.addWidget(QLabel("风格图片尺寸:"), 2, 0)
        self.adain_single_style_size_spinbox = QSpinBox()
        self.adain_single_style_size_spinbox.setRange(0, 2048)
        self.adain_single_style_size_spinbox.setValue(512)
        param_layout.addWidget(self.adain_single_style_size_spinbox, 2, 1)
        
        # 中心裁剪
        self.adain_single_crop_checkbox = QCheckBox("中心裁剪")
        param_layout.addWidget(self.adain_single_crop_checkbox, 3, 0, 1, 2)
        
        # 保持颜色
        self.adain_single_preserve_color_checkbox = QCheckBox("保持颜色")
        param_layout.addWidget(self.adain_single_preserve_color_checkbox, 4, 0, 1, 2)
        
        layout.addWidget(param_group)
        
        # 输出设置
        output_group = QGroupBox("输出设置")
        output_layout = QHBoxLayout(output_group)
        self.adain_single_output_edit = QLineEdit("./output/adain_single/")
        output_btn = QPushButton("浏览...")
        output_btn.clicked.connect(lambda: self.select_directory(self.adain_single_output_edit))
        output_layout.addWidget(self.adain_single_output_edit)
        output_layout.addWidget(output_btn)
        layout.addWidget(output_group)
        
        # 预览区域
        preview_group = QGroupBox("预览")
        preview_layout = QHBoxLayout(preview_group)
        
        # 内容图片预览
        content_preview = QWidget()
        content_layout = QVBoxLayout(content_preview)
        content_layout.addWidget(QLabel("内容图片"))
        self.adain_single_content_label = QLabel()
        self.adain_single_content_label.setFixedSize(256, 256)
        self.adain_single_content_label.setAlignment(Qt.AlignCenter)
        self.adain_single_content_label.setStyleSheet("border: 1px solid #ccc;")
        content_layout.addWidget(self.adain_single_content_label)
        preview_layout.addWidget(content_preview)
        
        # 风格图片预览
        style_preview = QWidget()
        style_layout = QVBoxLayout(style_preview)
        style_layout.addWidget(QLabel("风格图片"))
        self.adain_single_style_label = QLabel()
        self.adain_single_style_label.setFixedSize(256, 256)
        self.adain_single_style_label.setAlignment(Qt.AlignCenter)
        self.adain_single_style_label.setStyleSheet("border: 1px solid #ccc;")
        style_layout.addWidget(self.adain_single_style_label)
        preview_layout.addWidget(style_preview)
        
        # 结果预览
        result_preview = QWidget()
        result_layout = QVBoxLayout(result_preview)
        result_layout.addWidget(QLabel("生成结果"))
        self.adain_single_result_label = QLabel()
        self.adain_single_result_label.setFixedSize(256, 256)
        self.adain_single_result_label.setAlignment(Qt.AlignCenter)
        self.adain_single_result_label.setStyleSheet("border: 1px solid #ccc;")
        result_layout.addWidget(self.adain_single_result_label)
        preview_layout.addWidget(result_preview)
        
        layout.addWidget(preview_group)
        
        # 进度条和按钮
        bottom_layout = QHBoxLayout()
        
        self.adain_single_progress_bar = QProgressBar()
        self.adain_single_progress_bar.setRange(0, 100)
        bottom_layout.addWidget(self.adain_single_progress_bar)
        
        self.adain_single_run_btn = QPushButton("开始风格迁移")
        self.adain_single_run_btn.clicked.connect(self.run_adain_single_transfer)
        bottom_layout.addWidget(self.adain_single_run_btn)
        
        layout.addLayout(bottom_layout)
        
        return widget
    
    def create_adain_batch_tab(self):
        """创建批量风格迁移标签页"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # 内容图片目录选择
        content_group = QGroupBox("内容图片目录")
        content_layout = QHBoxLayout(content_group)
        self.adain_batch_content_edit = QLineEdit()
        self.adain_batch_content_edit.setPlaceholderText("选择内容图片目录")
        content_btn = QPushButton("浏览...")
        content_btn.clicked.connect(lambda: self.select_directory(self.adain_batch_content_edit))
        content_layout.addWidget(self.adain_batch_content_edit)
        content_layout.addWidget(content_btn)
        layout.addWidget(content_group)
        
        # 风格图片选择
        style_group = QGroupBox("风格图片")
        style_layout = QHBoxLayout(style_group)
        self.adain_batch_style_edit = QLineEdit()
        self.adain_batch_style_edit.setPlaceholderText("选择风格图片路径")
        style_btn = QPushButton("浏览...")
        style_btn.clicked.connect(lambda: self.select_image(self.adain_batch_style_edit, self.adain_batch_style_label))
        style_layout.addWidget(self.adain_batch_style_edit)
        style_layout.addWidget(style_btn)
        layout.addWidget(style_group)
        
        # 风格图片预览
        style_preview_group = QGroupBox("风格图片预览")
        style_preview_layout = QHBoxLayout(style_preview_group)
        self.adain_batch_style_label = QLabel()
        self.adain_batch_style_label.setFixedSize(256, 256)
        self.adain_batch_style_label.setAlignment(Qt.AlignCenter)
        self.adain_batch_style_label.setStyleSheet("border: 1px solid #ccc;")
        style_preview_layout.addWidget(self.adain_batch_style_label)
        layout.addWidget(style_preview_group)
        
        # 参数设置
        param_group = QGroupBox("参数设置")
        param_layout = QGridLayout(param_group)
        
        # Alpha参数
        param_layout.addWidget(QLabel("Alpha (风格强度):"), 0, 0)
        self.adain_batch_alpha_spinbox = QDoubleSpinBox()
        self.adain_batch_alpha_spinbox.setRange(0.0, 1.0)
        self.adain_batch_alpha_spinbox.setValue(1.0)
        self.adain_batch_alpha_spinbox.setSingleStep(0.1)
        param_layout.addWidget(self.adain_batch_alpha_spinbox, 0, 1)
        
        # 内容图片尺寸
        param_layout.addWidget(QLabel("内容图片尺寸:"), 1, 0)
        self.adain_batch_content_size_spinbox = QSpinBox()
        self.adain_batch_content_size_spinbox.setRange(0, 2048)
        self.adain_batch_content_size_spinbox.setValue(512)
        param_layout.addWidget(self.adain_batch_content_size_spinbox, 1, 1)
        
        # 风格图片尺寸
        param_layout.addWidget(QLabel("风格图片尺寸:"), 2, 0)
        self.adain_batch_style_size_spinbox = QSpinBox()
        self.adain_batch_style_size_spinbox.setRange(0, 2048)
        self.adain_batch_style_size_spinbox.setValue(512)
        param_layout.addWidget(self.adain_batch_style_size_spinbox, 2, 1)
        
        # 中心裁剪
        self.adain_batch_crop_checkbox = QCheckBox("中心裁剪")
        param_layout.addWidget(self.adain_batch_crop_checkbox, 3, 0, 1, 2)
        
        # 保持颜色
        self.adain_batch_preserve_color_checkbox = QCheckBox("保持颜色")
        param_layout.addWidget(self.adain_batch_preserve_color_checkbox, 4, 0, 1, 2)
        
        layout.addWidget(param_group)
        
        # 输出设置
        output_group = QGroupBox("输出设置")
        output_layout = QHBoxLayout(output_group)
        self.adain_batch_output_edit = QLineEdit("./output/adain_batch/")
        output_btn = QPushButton("浏览...")
        output_btn.clicked.connect(lambda: self.select_directory(self.adain_batch_output_edit))
        output_layout.addWidget(self.adain_batch_output_edit)
        output_layout.addWidget(output_btn)
        layout.addWidget(output_group)
        
        # 进度条和按钮
        bottom_layout = QHBoxLayout()
        
        self.adain_batch_progress_bar = QProgressBar()
        self.adain_batch_progress_bar.setRange(0, 100)
        bottom_layout.addWidget(self.adain_batch_progress_bar)
        
        self.adain_batch_run_btn = QPushButton("开始批量风格迁移")
        self.adain_batch_run_btn.clicked.connect(self.run_adain_batch_transfer)
        bottom_layout.addWidget(self.adain_batch_run_btn)
        
        layout.addLayout(bottom_layout)
        
        return widget
    
    def create_dualstylegan_tab(self):
        """创建专注人像风格迁移标签页"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # 内容图片选择
        content_group = QGroupBox("人像图片")
        content_layout = QHBoxLayout(content_group)
        self.dual_content_edit = QLineEdit()
        self.dual_content_edit.setPlaceholderText("选择人像图片路径")
        content_btn = QPushButton("浏览...")
        content_btn.clicked.connect(lambda: self.select_image(self.dual_content_edit, self.dual_content_label))
        content_layout.addWidget(self.dual_content_edit)
        content_layout.addWidget(content_btn)
        layout.addWidget(content_group)
        
        # 风格选择
        style_group = QGroupBox("风格设置")
        style_layout = QVBoxLayout(style_group)
        
        self.dual_style_combo = QComboBox()
        style_layout.addWidget(QLabel("风格类型:"))
        style_layout.addWidget(self.dual_style_combo)
        
        self.dual_style_id_spin = QSpinBox()
        self.dual_style_id_spin.setRange(0, 100)
        style_layout.addWidget(QLabel("风格ID:"))
        style_layout.addWidget(self.dual_style_id_spin)
        
        self.dual_style_name_label = QLabel("风格名称: -")
        style_layout.addWidget(self.dual_style_name_label)
        
        layout.addWidget(style_group)
        
        # 参数设置
        param_group = QGroupBox("参数设置")
        param_layout = QVBoxLayout(param_group)
        
        # Truncation
        trunc_layout = QHBoxLayout()
        trunc_layout.addWidget(QLabel("风格强度 (Truncation):"))
        self.dual_trunc_slider = QSlider(Qt.Horizontal)
        self.dual_trunc_slider.setRange(0, 100)
        self.dual_trunc_slider.setValue(75)
        self.dual_trunc_label = QLabel("0.75")
        self.dual_trunc_slider.valueChanged.connect(lambda v: self.dual_trunc_label.setText(str(v/100)))
        trunc_layout.addWidget(self.dual_trunc_slider)
        trunc_layout.addWidget(self.dual_trunc_label)
        param_layout.addLayout(trunc_layout)
        
        # Weight
        weight_layout = QHBoxLayout()
        weight_layout.addWidget(QLabel("内容保留权重:"))
        self.dual_weight_slider = QSlider(Qt.Horizontal)
        self.dual_weight_slider.setRange(0, 100)
        self.dual_weight_slider.setValue(75)
        self.dual_weight_label = QLabel("0.75")
        self.dual_weight_slider.valueChanged.connect(lambda v: self.dual_weight_label.setText(str(v/100)))
        weight_layout.addWidget(self.dual_weight_slider)
        weight_layout.addWidget(self.dual_weight_label)
        param_layout.addLayout(weight_layout)
        
        # 保留颜色
        self.dual_preserve_color_check = QCheckBox("保留原始肤色")
        param_layout.addWidget(self.dual_preserve_color_check)
        
        layout.addWidget(param_group)
        
        # 输出设置
        output_group = QGroupBox("输出设置")
        output_layout = QHBoxLayout(output_group)
        self.dual_output_edit = QLineEdit("./output/portrait/")
        output_btn = QPushButton("浏览...")
        output_btn.clicked.connect(lambda: self.select_directory(self.dual_output_edit))
        output_layout.addWidget(self.dual_output_edit)
        output_layout.addWidget(output_btn)
        layout.addWidget(output_group)
        
        # 预览区域
        preview_group = QGroupBox("预览")
        preview_layout = QHBoxLayout(preview_group)
        
        # 内容图片预览
        content_preview = QWidget()
        content_layout = QVBoxLayout(content_preview)
        content_layout.addWidget(QLabel("原始人像"))
        self.dual_content_label = QLabel()
        self.dual_content_label.setFixedSize(256, 256)
        self.dual_content_label.setAlignment(Qt.AlignCenter)
        self.dual_content_label.setStyleSheet("border: 1px solid #ccc;")
        content_layout.addWidget(self.dual_content_label)
        preview_layout.addWidget(content_preview)
        
        # 结果预览
        result_preview = QWidget()
        result_layout = QVBoxLayout(result_preview)
        result_layout.addWidget(QLabel("风格化结果"))
        self.dual_result_label = QLabel()
        self.dual_result_label.setFixedSize(256, 256)
        self.dual_result_label.setAlignment(Qt.AlignCenter)
        self.dual_result_label.setStyleSheet("border: 1px solid #ccc;")
        result_layout.addWidget(self.dual_result_label)
        preview_layout.addWidget(result_preview)
        
        layout.addWidget(preview_group)
        
        # 进度条和按钮
        bottom_layout = QHBoxLayout()
        
        self.dual_progress_bar = QProgressBar()
        self.dual_progress_bar.setRange(0, 100)
        bottom_layout.addWidget(self.dual_progress_bar)
        
        self.dual_run_btn = QPushButton("开始风格迁移")
        self.dual_run_btn.clicked.connect(self.run_dualstylegan_transfer)
        bottom_layout.addWidget(self.dual_run_btn)
        
        layout.addLayout(bottom_layout)
        
        # 加载风格列表
        self.load_dual_style_list()
        
        return widget
    
    def select_image(self, line_edit, label):
        path, _ = QFileDialog.getOpenFileName(self, "选择图片", "", "图片文件 (*.jpg *.jpeg *.png *.bmp)")
        if path:
            line_edit.setText(path)
            pixmap = QPixmap(path)
            pixmap = pixmap.scaled(256, 256, Qt.KeepAspectRatio)
            label.setPixmap(pixmap)
    
    def select_directory(self, line_edit):
        path = QFileDialog.getExistingDirectory(self, "选择目录")
        if path:
            line_edit.setText(path)
    
    def load_dual_style_list(self):
        styles = self.dualstylegan_engine.get_available_styles()
        self.dual_style_combo.addItems(styles)
        if styles:
            self.dual_style_combo.currentTextChanged.connect(self.on_dual_style_changed)
            self.on_dual_style_changed(styles[0])
    
    def on_dual_style_changed(self, style_name):
        max_id = self.dualstylegan_engine.get_max_style_id(style_name)
        self.dual_style_id_spin.setRange(0, max_id)
        self.dual_style_id_spin.setValue(0)
        style_names = self.dualstylegan_engine.get_style_names(style_name)
        if style_names:
            self.dual_style_name_label.setText(f"风格名称: {style_names[0]}")
        self.dual_style_id_spin.valueChanged.connect(lambda: self.update_dual_style_name(style_name))
    
    def update_dual_style_name(self, style_name):
        style_names = self.dualstylegan_engine.get_style_names(style_name)
        idx = self.dual_style_id_spin.value()
        if style_names and idx < len(style_names):
            self.dual_style_name_label.setText(f"风格名称: {style_names[idx]}")
    
    def run_adain_single_transfer(self):
        """运行单张AdaIN风格迁移"""
        content_path = self.adain_single_content_edit.text()
        style_path = self.adain_single_style_edit.text()
        output_path = self.adain_single_output_edit.text()
        
        if not content_path or not style_path:
            QMessageBox.warning(self, "警告", "请选择内容图片和风格图片")
            return
        
        os.makedirs(output_path, exist_ok=True)
        content_name = os.path.splitext(os.path.basename(content_path))[0]
        style_name = os.path.splitext(os.path.basename(style_path))[0]
        output_file = os.path.join(output_path, f"{content_name}_stylized_{style_name}.jpg")
        
        params = {
            'content_path': content_path,
            'style_path': style_path,
            'output_path': output_file,
            'content_size': self.adain_single_content_size_spinbox.value(),
            'style_size': self.adain_single_style_size_spinbox.value(),
            'alpha': self.adain_single_alpha_spinbox.value(),
            'crop': self.adain_single_crop_checkbox.isChecked(),
            'preserve_color': self.adain_single_preserve_color_checkbox.isChecked()
        }
        
        self.adain_single_run_btn.setEnabled(False)
        self.adain_single_progress_bar.setValue(0)
        
        self.adain_single_thread = ProcessingThread(self.adain_engine, 'adain_single', **params)
        self.adain_single_thread.progress.connect(self.adain_single_progress_bar.setValue)
        self.adain_single_thread.finished.connect(lambda s, m, o: self.on_adain_single_finished(s, m, o, output_file))
        self.adain_single_thread.error.connect(self.on_adain_single_error)
        self.adain_single_thread.start()
    
    def on_adain_single_finished(self, success, message, output_path, display_path):
        self.adain_single_run_btn.setEnabled(True)
        if success:
            QMessageBox.information(self, "完成", message)
            pixmap = QPixmap(display_path)
            pixmap = pixmap.scaled(256, 256, Qt.KeepAspectRatio)
            self.adain_single_result_label.setPixmap(pixmap)
        else:
            QMessageBox.critical(self, "错误", message)
    
    def on_adain_single_error(self, error_msg):
        QMessageBox.critical(self, "错误", f"运行失败:\n{error_msg}")
        self.adain_single_run_btn.setEnabled(True)
    
    def run_adain_batch_transfer(self):
        """运行批量AdaIN风格迁移"""
        content_dir = self.adain_batch_content_edit.text()
        style_path = self.adain_batch_style_edit.text()
        output_path = self.adain_batch_output_edit.text()
        
        if not content_dir or not style_path:
            QMessageBox.warning(self, "警告", "请选择内容图片目录和风格图片")
            return
        
        if not os.path.isdir(content_dir):
            QMessageBox.warning(self, "警告", "请选择有效的内容图片目录")
            return
        
        os.makedirs(output_path, exist_ok=True)
        
        params = {
            'content_dir': content_dir,
            'style_path': style_path,
            'output_path': output_path,
            'content_size': self.adain_batch_content_size_spinbox.value(),
            'style_size': self.adain_batch_style_size_spinbox.value(),
            'alpha': self.adain_batch_alpha_spinbox.value(),
            'crop': self.adain_batch_crop_checkbox.isChecked(),
            'preserve_color': self.adain_batch_preserve_color_checkbox.isChecked()
        }
        
        self.adain_batch_run_btn.setEnabled(False)
        self.adain_batch_progress_bar.setValue(0)
        
        self.adain_batch_thread = ProcessingThread(self.adain_engine, 'adain_batch', **params)
        self.adain_batch_thread.progress.connect(self.adain_batch_progress_bar.setValue)
        self.adain_batch_thread.finished.connect(self.on_adain_batch_finished)
        self.adain_batch_thread.error.connect(self.on_adain_batch_error)
        self.adain_batch_thread.start()
    
    def on_adain_batch_finished(self, success, message, output_path):
        self.adain_batch_run_btn.setEnabled(True)
        if success:
            QMessageBox.information(self, "批量处理完成", message)
        else:
            QMessageBox.critical(self, "错误", message)
    
    def on_adain_batch_error(self, error_msg):
        QMessageBox.critical(self, "错误", f"运行失败:\n{error_msg}")
        self.adain_batch_run_btn.setEnabled(True)
    
    def run_dualstylegan_transfer(self):
        """运行人像风格迁移"""
        content_path = self.dual_content_edit.text()
        style_type = self.dual_style_combo.currentText()
        style_id = self.dual_style_id_spin.value()
        output_path = self.dual_output_edit.text()
        
        if not content_path:
            QMessageBox.warning(self, "警告", "请选择人像图片")
            return
        
        os.makedirs(output_path, exist_ok=True)
        content_name = os.path.splitext(os.path.basename(content_path))[0]
        output_file = os.path.join(output_path, f"{style_type}_{content_name}.jpg")
        
        params = {
            'content_path': content_path,
            'style_type': style_type,
            'style_id': style_id,
            'output_path': output_file,
            'truncation': self.dual_trunc_slider.value() / 100,
            'weight': self.dual_weight_slider.value() / 100,
            'preserve_color': self.dual_preserve_color_check.isChecked()
        }
        
        self.dual_run_btn.setEnabled(False)
        self.dual_progress_bar.setValue(0)
        
        self.dual_thread = ProcessingThread(self.dualstylegan_engine, 'dualstylegan', **params)
        self.dual_thread.progress.connect(self.dual_progress_bar.setValue)
        self.dual_thread.finished.connect(lambda s, m, o: self.on_dual_finished(s, m, o, output_file))
        self.dual_thread.error.connect(self.on_dual_error)
        self.dual_thread.start()
    
    def on_dual_finished(self, success, message, output_path, display_path):
        self.dual_run_btn.setEnabled(True)
        if success:
            QMessageBox.information(self, "完成", message)
            pixmap = QPixmap(display_path)
            pixmap = pixmap.scaled(256, 256, Qt.KeepAspectRatio)
            self.dual_result_label.setPixmap(pixmap)
        else:
            QMessageBox.critical(self, "错误", message)
    
    def on_dual_error(self, error_msg):
        QMessageBox.critical(self, "错误", f"运行失败:\n{error_msg}")
        self.dual_run_btn.setEnabled(True)
    
    def create_model_manager_tab(self):
        """创建模型管理标签页 - 完全按照AdaIN页面风格"""
        widget = QWidget()
        layout = QVBoxLayout(widget)
        
        # Decoder模型选择
        decoder_group = QGroupBox("Decoder模型")
        decoder_layout = QHBoxLayout(decoder_group)
        self.adain_decoder_edit = QLineEdit()
        self.adain_decoder_edit.setPlaceholderText("选择Decoder模型文件")
        decoder_btn = QPushButton("浏览...")
        decoder_btn.clicked.connect(lambda: self.browse_adain_decoder())
        decoder_layout.addWidget(self.adain_decoder_edit)
        decoder_layout.addWidget(decoder_btn)
        layout.addWidget(decoder_group)
        
        # VGG模型选择
        vgg_group = QGroupBox("VGG模型")
        vgg_layout = QHBoxLayout(vgg_group)
        self.adain_vgg_edit = QLineEdit()
        self.adain_vgg_edit.setPlaceholderText("选择VGG模型文件")
        vgg_btn = QPushButton("浏览...")
        vgg_btn.clicked.connect(lambda: self.browse_adain_vgg())
        vgg_layout.addWidget(self.adain_vgg_edit)
        vgg_layout.addWidget(vgg_btn)
        layout.addWidget(vgg_group)
        
        # 参数设置
        param_group = QGroupBox("参数设置")
        param_layout = QGridLayout(param_group)
        
        # 运行设备
        param_layout.addWidget(QLabel("运行设备:"), 0, 0)
        self.adain_device_combo = QComboBox()
        self.adain_device_combo.addItems(['CPU', 'GPU'])
        param_layout.addWidget(self.adain_device_combo, 0, 1)
        
        # 模型路径显示
        param_layout.addWidget(QLabel("Decoder路径:"), 1, 0)
        self.decoder_path_label = QLabel("未设置")
        self.decoder_path_label.setStyleSheet("color: blue;")
        param_layout.addWidget(self.decoder_path_label, 1, 1)
        
        param_layout.addWidget(QLabel("VGG路径:"), 2, 0)
        self.vgg_path_label = QLabel("未设置")
        self.vgg_path_label.setStyleSheet("color: blue;")
        param_layout.addWidget(self.vgg_path_label, 2, 1)
        
        layout.addWidget(param_group)
        
        # 输出设置
        output_group = QGroupBox("配置文件")
        output_layout = QHBoxLayout(output_group)
        self.config_file_edit = QLineEdit("./model_config.json")
        self.config_file_edit.setReadOnly(True)
        output_layout.addWidget(self.config_file_edit)
        layout.addWidget(output_group)
        
        # 预览区域（显示模型信息）
        preview_group = QGroupBox("模型信息")
        preview_layout = QHBoxLayout(preview_group)
        
        # Decoder信息
        decoder_info = QWidget()
        decoder_info_layout = QVBoxLayout(decoder_info)
        decoder_info_layout.addWidget(QLabel("Decoder"))
        self.decoder_info_label = QLabel("等待加载...")
        self.decoder_info_label.setFixedSize(180, 120)
        self.decoder_info_label.setAlignment(Qt.AlignCenter)
        self.decoder_info_label.setStyleSheet("border: 1px solid #ccc;")
        decoder_info_layout.addWidget(self.decoder_info_label)
        preview_layout.addWidget(decoder_info)
        
        # VGG信息
        vgg_info = QWidget()
        vgg_info_layout = QVBoxLayout(vgg_info)
        vgg_info_layout.addWidget(QLabel("VGG"))
        self.vgg_info_label = QLabel("等待加载...")
        self.vgg_info_label.setFixedSize(180, 120)
        self.vgg_info_label.setAlignment(Qt.AlignCenter)
        self.vgg_info_label.setStyleSheet("border: 1px solid #ccc;")
        vgg_info_layout.addWidget(self.vgg_info_label)
        preview_layout.addWidget(vgg_info)
        
        # 设备信息
        device_info = QWidget()
        device_info_layout = QVBoxLayout(device_info)
        device_info_layout.addWidget(QLabel("设备状态"))
        self.device_info_label = QLabel("未检测")
        self.device_info_label.setFixedSize(180, 120)
        self.device_info_label.setAlignment(Qt.AlignCenter)
        self.device_info_label.setStyleSheet("border: 1px solid #ccc;")
        device_info_layout.addWidget(self.device_info_label)
        preview_layout.addWidget(device_info)
        
        preview_layout.addStretch()
        layout.addWidget(preview_group)
        
        # 底部按钮
        bottom_layout = QHBoxLayout()
        
        self.model_progress_bar = QProgressBar()
        self.model_progress_bar.setRange(0, 100)
        self.model_progress_bar.setValue(0)
        bottom_layout.addWidget(self.model_progress_bar)
        
        save_btn = QPushButton("保存配置")
        save_btn.clicked.connect(self.save_adain_config)
        bottom_layout.addWidget(save_btn)
        
        refresh_btn = QPushButton("刷新状态")
        refresh_btn.clicked.connect(self.refresh_model_status)
        bottom_layout.addWidget(refresh_btn)
        
        layout.addLayout(bottom_layout)
        
        # 加载当前配置
        self.load_current_config()
        self.refresh_model_status()
        
        return widget
    
    # AdaIN模型浏览方法
    def browse_adain_decoder(self):
        """浏览AdaIN Decoder模型文件"""
        path, _ = QFileDialog.getOpenFileName(self, "选择Decoder模型", "", "模型文件 (*.pth)")
        if path:
            self.adain_decoder_edit.setText(path)
    
    def browse_adain_vgg(self):
        """浏览AdaIN VGG模型文件"""
        path, _ = QFileDialog.getOpenFileName(self, "选择VGG模型", "", "模型文件 (*.pth)")
        if path:
            self.adain_vgg_edit.setText(path)
    
    def save_adain_config(self):
        """保存AdaIN配置"""
        decoder_path = self.adain_decoder_edit.text()
        vgg_path = self.adain_vgg_edit.text()
        device = self.adain_device_combo.currentText()
        
        if not decoder_path or not vgg_path:
            QMessageBox.warning(self, "警告", "请填写完整的模型路径")
            return
        
        if not os.path.exists(decoder_path):
            QMessageBox.warning(self, "警告", "Decoder模型文件不存在")
            return
        
        if not os.path.exists(vgg_path):
            QMessageBox.warning(self, "警告", "VGG模型文件不存在")
            return
        
        # 保存配置
        self.model_manager.config['adain']['decoder_path'] = decoder_path
        self.model_manager.config['adain']['vgg_path'] = vgg_path
        self.model_manager.config['adain']['device'] = device
        self.model_manager._save_config()
        
        QMessageBox.information(self, "成功", "AdaIN配置已保存")
    
    def refresh_model_status(self):
        """刷新模型状态信息"""
        # 更新路径显示
        decoder_path = self.adain_decoder_edit.text()
        vgg_path = self.adain_vgg_edit.text()
        
        if decoder_path and os.path.exists(decoder_path):
            self.decoder_path_label.setText(os.path.basename(decoder_path))
            self.decoder_info_label.setText("✓ 文件存在\n点击保存配置")
            self.decoder_info_label.setStyleSheet("border: 1px solid #ccc; color: green;")
        else:
            self.decoder_path_label.setText("未设置或不存在")
            self.decoder_info_label.setText("✗ 文件未找到")
            self.decoder_info_label.setStyleSheet("border: 1px solid #ccc; color: red;")
        
        if vgg_path and os.path.exists(vgg_path):
            self.vgg_path_label.setText(os.path.basename(vgg_path))
            self.vgg_info_label.setText("✓ 文件存在\n点击保存配置")
            self.vgg_info_label.setStyleSheet("border: 1px solid #ccc; color: green;")
        else:
            self.vgg_path_label.setText("未设置或不存在")
            self.vgg_info_label.setText("✗ 文件未找到")
            self.vgg_info_label.setStyleSheet("border: 1px solid #ccc; color: red;")
        
        # 检测GPU状态
        try:
            import torch
            if torch.cuda.is_available():
                gpu_name = torch.cuda.get_device_name(0)
                self.device_info_label.setText(f"✓ GPU可用\n{gpu_name}")
                self.device_info_label.setStyleSheet("border: 1px solid #ccc; color: green;")
            else:
                self.device_info_label.setText("✓ CPU模式\nGPU不可用")
                self.device_info_label.setStyleSheet("border: 1px solid #ccc; color: orange;")
        except:
            self.device_info_label.setText("✗ 检测失败\n使用CPU")
            self.device_info_label.setStyleSheet("border: 1px solid #ccc; color: red;")
    
    def load_current_config(self):
        """加载当前模型配置"""
        config = self.model_manager.config
        
        # 加载AdaIN配置
        if 'adain' in config:
            self.adain_decoder_edit.setText(config['adain'].get('decoder_path', ''))
            self.adain_vgg_edit.setText(config['adain'].get('vgg_path', ''))
            device = config['adain'].get('device', 'GPU')
            index = self.adain_device_combo.findText(device)
            if index >= 0:
                self.adain_device_combo.setCurrentIndex(index)


if __name__ == "__main__":
    app = QApplication(sys.argv)
    window = StyleTransferGUI()
    window.show()
    sys.exit(app.exec_())