import os
import json
import shutil

class ModelManager:
    """模型管理器 - 用于管理和配置自定义模型"""
    
    def __init__(self):
        self.project_root = os.path.dirname(os.path.dirname(__file__))
        self.models_dir = os.path.join(self.project_root, 'checkpoint')
        self.config_file = os.path.join(self.project_root, 'model_config.json')
        
        # 模型类型定义
        self.model_types = {
            'adain': {
                'name': 'AdaIN 风格迁移',
                'description': '基于Adaptive Instance Normalization的实时风格迁移模型',
                'required_files': ['decoder.pth', 'vgg_normalised.pth'],
                'default_path': 'adain'
            },
            'dualstylegan': {
                'name': 'DualStyleGAN 人像迁移',
                'description': '基于双路径架构的高分辨率人像风格迁移模型',
                'required_files': ['generator.pt', 'encoder.pt'],
                'default_path': 'dualstylegan'
            }
        }
        
        # 加载配置
        self.config = self._load_config()
    
    def _load_config(self):
        """加载模型配置文件"""
        if os.path.exists(self.config_file):
            try:
                with open(self.config_file, 'r', encoding='utf-8') as f:
                    return json.load(f)
            except:
                return self._get_default_config()
        return self._get_default_config()
    
    def _get_default_config(self):
        """获取默认配置"""
        return {
            'adain': {
                'enabled': True,
                'decoder_path': os.path.join(self.models_dir, 'adain', 'decoder.pth'),
                'vgg_path': os.path.join(self.models_dir, 'adain', 'vgg_normalised.pth')
            },
            'dualstylegan': {
                'enabled': True,
                'generator_path': os.path.join(self.models_dir, 'dualstylegan', 'generator.pt'),
                'encoder_path': os.path.join(self.models_dir, 'dualstylegan', 'encoder.pt')
            },
            'custom_models': []
        }
    
    def _save_config(self):
        """保存配置文件"""
        os.makedirs(os.path.dirname(self.config_file), exist_ok=True)
        with open(self.config_file, 'w', encoding='utf-8') as f:
            json.dump(self.config, f, indent=2, ensure_ascii=False)
    
    def get_model_info(self, model_type):
        """获取模型信息"""
        if model_type not in self.model_types:
            return None
        
        info = self.model_types[model_type].copy()
        info['config'] = self.config.get(model_type, {})
        info['installed'] = self.is_model_installed(model_type)
        
        return info
    
    def is_model_installed(self, model_type):
        """检查模型是否已安装"""
        if model_type not in self.model_types:
            return False
        
        model_info = self.model_types[model_type]
        model_path = os.path.join(self.models_dir, model_info['default_path'])
        
        if not os.path.exists(model_path):
            return False
        
        for required_file in model_info['required_files']:
            if not os.path.exists(os.path.join(model_path, required_file)):
                return False
        
        return True
    
    def get_all_models(self):
        """获取所有模型列表"""
        models = []
        for model_type, info in self.model_types.items():
            models.append({
                'type': model_type,
                'name': info['name'],
                'description': info['description'],
                'installed': self.is_model_installed(model_type),
                'config': self.config.get(model_type, {})
            })
        return models
    
    def add_custom_model(self, model_name, model_type, model_path, description=''):
        """添加自定义模型"""
        custom_model = {
            'name': model_name,
            'type': model_type,
            'path': model_path,
            'description': description,
            'added_at': os.path.getmtime(model_path) if os.path.exists(model_path) else 0
        }
        
        # 检查是否已存在
        for existing in self.config.get('custom_models', []):
            if existing['name'] == model_name:
                return False, "模型名称已存在"
        
        self.config.setdefault('custom_models', []).append(custom_model)
        self._save_config()
        return True, "添加成功"
    
    def remove_custom_model(self, model_name):
        """移除自定义模型"""
        custom_models = self.config.get('custom_models', [])
        original_count = len(custom_models)
        
        self.config['custom_models'] = [m for m in custom_models if m['name'] != model_name]
        
        if len(self.config['custom_models']) < original_count:
            self._save_config()
            return True, "移除成功"
        return False, "模型不存在"
    
    def get_custom_models(self):
        """获取所有自定义模型"""
        return self.config.get('custom_models', [])
    
    def update_model_path(self, model_type, path_type, new_path):
        """更新模型路径配置"""
        if model_type not in self.config:
            return False, "模型类型不存在"
        
        if path_type not in self.config[model_type]:
            return False, "路径类型不存在"
        
        if not os.path.exists(new_path):
            return False, "文件不存在"
        
        self.config[model_type][path_type] = new_path
        self._save_config()
        return True, "更新成功"
    
    def install_model(self, model_type, source_files):
        """安装模型文件"""
        if model_type not in self.model_types:
            return False, "不支持的模型类型"
        
        model_info = self.model_types[model_type]
        target_path = os.path.join(self.models_dir, model_info['default_path'])
        os.makedirs(target_path, exist_ok=True)
        
        # 复制文件
        for required_file in model_info['required_files']:
            if required_file in source_files:
                src_path = source_files[required_file]
                dst_path = os.path.join(target_path, required_file)
                try:
                    shutil.copy(src_path, dst_path)
                except Exception as e:
                    return False, f"复制文件失败: {str(e)}"
        
        return True, "安装成功"
    
    def validate_model(self, model_type, files):
        """验证模型文件是否完整"""
        if model_type not in self.model_types:
            return False, "不支持的模型类型"
        
        model_info = self.model_types[model_type]
        missing_files = []
        
        for required_file in model_info['required_files']:
            if required_file not in files:
                missing_files.append(required_file)
        
        if missing_files:
            return False, f"缺少必要文件: {', '.join(missing_files)}"
        
        return True, "验证通过"
    
    def get_model_stats(self):
        """获取模型统计信息"""
        stats = {
            'total_models': len(self.model_types),
            'installed_models': sum(1 for mt in self.model_types if self.is_model_installed(mt)),
            'custom_models': len(self.config.get('custom_models', [])),
            'models_dir': self.models_dir,
            'config_file': self.config_file
        }
        return stats