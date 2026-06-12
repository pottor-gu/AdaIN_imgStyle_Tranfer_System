import os
import numpy as np
import torch
from torchvision import transforms
from torch.nn import functional as F
from PIL import Image
import cv2

# 使用内部模型路径
models_dir = os.path.join(os.path.dirname(__file__), '..', 'models', 'dualstylegan')

from models.dualstylegan.dualstylegan import DualStyleGAN
from models.dualstylegan.encoder.psp import pSp
from argparse import Namespace


class DualStyleGANEngine:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.generator = None
        self.encoder = None
        self.exstyles = {}
        self.current_style = None
        self.initialized = False
    
    def get_available_styles(self):
        checkpoint_path = os.path.join(models_dir, 'checkpoint')
        if os.path.exists(checkpoint_path):
            return [d for d in os.listdir(checkpoint_path) if os.path.isdir(os.path.join(checkpoint_path, d)) and d != 'encoder']
        return []
    
    def get_max_style_id(self, style_name):
        style_names = self.get_style_names(style_name)
        return len(style_names) - 1 if style_names else 0
    
    def get_style_names(self, style_name):
        if style_name in self.exstyles:
            return list(self.exstyles[style_name].keys())
        
        checkpoint_path = os.path.join(models_dir, 'checkpoint', style_name)
        exstyle_path = os.path.join(checkpoint_path, 'refined_exstyle_code.npy')
        if not os.path.exists(exstyle_path):
            exstyle_path = os.path.join(checkpoint_path, 'exstyle_code.npy')
        
        if os.path.exists(exstyle_path):
            exstyles = np.load(exstyle_path, allow_pickle=True).item()
            self.exstyles[style_name] = exstyles
            return list(exstyles.keys())
        return []
    
    def initialize_models(self, style_name='cartoon'):
        try:
            checkpoint_path = os.path.join(models_dir, 'checkpoint')
            
            # 加载Generator
            generator = DualStyleGAN(1024, 512, 8, 2, res_index=6)
            generator.eval()
            
            model_path = os.path.join(checkpoint_path, style_name, 'generator.pt')
            if not os.path.exists(model_path):
                return False, f"未找到Generator模型: {model_path}"
            
            ckpt = torch.load(model_path, map_location=lambda storage, loc: storage)
            generator.load_state_dict(ckpt["g_ema"])
            generator = generator.to(self.device)
            self.generator = generator
            
            # 加载Encoder
            encoder_path = os.path.join(checkpoint_path, 'encoder.pt')
            if not os.path.exists(encoder_path):
                return False, f"未找到Encoder模型: {encoder_path}"
            
            ckpt = torch.load(encoder_path, map_location='cpu')
            opts = ckpt['opts']
            opts['checkpoint_path'] = encoder_path
            if 'output_size' not in opts:
                opts['output_size'] = 1024
            opts = Namespace(**opts)
            opts.device = self.device
            encoder = pSp(opts)
            encoder.eval()
            encoder.to(self.device)
            self.encoder = encoder
            
            # 加载风格代码
            exstyle_path = os.path.join(checkpoint_path, style_name, 'refined_exstyle_code.npy')
            if not os.path.exists(exstyle_path):
                exstyle_path = os.path.join(checkpoint_path, style_name, 'exstyle_code.npy')
            
            if os.path.exists(exstyle_path):
                self.exstyles[style_name] = np.load(exstyle_path, allow_pickle=True).item()
            
            self.current_style = style_name
            self.initialized = True
            return True, f"DualStyleGAN模型加载成功，使用设备: {self.device}"
        
        except Exception as e:
            import traceback
            return False, f"模型加载失败: {str(e)}\n{traceback.format_exc()}"
    
    def process(self, content_path, style_type, style_id, output_path, 
                truncation=0.75, weight=0.75, preserve_color=False):
        try:
            # 如果当前风格不同或未初始化，重新加载模型
            if not self.initialized or self.current_style != style_type:
                success, message = self.initialize_models(style_type)
                if not success:
                    return False, message, ""
            
            # 检查风格ID是否有效
            if style_type not in self.exstyles:
                return False, f"未找到风格类型: {style_type}", ""
            
            style_names = list(self.exstyles[style_type].keys())
            if style_id < 0 or style_id >= len(style_names):
                return False, f"无效的风格ID: {style_id}", ""
            
            # 加载内容图片
            transform = transforms.Compose([
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.5, 0.5, 0.5], std=[0.5, 0.5, 0.5]),
            ])
            
            img = Image.open(content_path).convert('RGB')
            I = transform(img).unsqueeze(dim=0).to(self.device)
            
            # 编码内容图片
            img_rec, instyle = self.encoder(
                F.adaptive_avg_pool2d(I, 256),
                randomize_noise=False,
                return_latents=True,
                z_plus_latent=True,
                return_z_plus_latent=True,
                resize=False
            )
            
            # 获取风格代码
            stylename = style_names[style_id]
            latent = torch.tensor(self.exstyles[style_type][stylename]).to(self.device)
            
            # 如果需要保留颜色
            if preserve_color:
                latent[:, 7:18] = instyle[:, 7:18]
            
            # 获取外在风格
            exstyle = self.generator.generator.style(
                latent.reshape(latent.shape[0] * latent.shape[1], latent.shape[2])
            ).reshape(latent.shape)
            
            # 设置权重
            weight_list = [weight] * 7 + [1] * 11
            
            # 生成结果
            img_gen, _ = self.generator(
                [instyle], exstyle,
                input_is_latent=False,
                z_plus_latent=True,
                truncation=truncation,
                truncation_latent=0,
                use_res=True,
                interp_weights=weight_list
            )
            
            img_gen = torch.clamp(img_gen.detach(), -1, 1)
            
            # 保存结果
            os.makedirs(os.path.dirname(output_path), exist_ok=True)
            self.save_image(img_gen[0].cpu(), output_path)
            
            return True, f"风格迁移完成，输出文件: {output_path}", output_path
        
        except Exception as e:
            import traceback
            return False, f"处理失败: {str(e)}\n{traceback.format_exc()}", ""
    
    def save_image(self, img, filename):
        tmp = ((img.detach().numpy().transpose(1, 2, 0) + 1.0) * 127.5).astype(np.uint8)
        cv2.imwrite(filename, cv2.cvtColor(tmp, cv2.COLOR_RGB2BGR))