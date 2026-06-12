import os
import torch
from torchvision import transforms
from PIL import Image
import torch.nn as nn

# 使用内部模型路径
models_dir = os.path.join(os.path.dirname(__file__), '..', 'models', 'adain')

from models.adain.function import adaptive_instance_normalization, coral
from models.adain.net import decoder, vgg


class AdaINEngine:
    def __init__(self):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.decoder = None
        self.vgg = None
        self.initialized = False
    
    def initialize_models(self):
        try:
            decoder_path = os.path.join(models_dir, 'decoder.pth')
            vgg_path = os.path.join(models_dir, 'vgg_normalised.pth')
            
            if not os.path.exists(decoder_path) or not os.path.exists(vgg_path):
                return False, "未找到模型文件，请将decoder.pth和vgg_normalised.pth放在models/adain目录下"
            
            # 创建VGG模型副本并加载权重
            self.vgg = nn.Sequential(*list(vgg.children()))
            self.vgg.load_state_dict(torch.load(vgg_path, map_location=self.device))
            self.vgg = self.vgg.to(self.device)
            self.vgg.eval()
            
            # 创建Decoder模型副本并加载权重
            self.decoder = nn.Sequential(*list(decoder.children()))
            self.decoder.load_state_dict(torch.load(decoder_path, map_location=self.device))
            self.decoder = self.decoder.to(self.device)
            self.decoder.eval()
            
            self.initialized = True
            return True, f"模型加载成功，使用设备: {self.device}"
        except Exception as e:
            import traceback
            return False, f"模型加载失败: {str(e)}\n{traceback.format_exc()}"
    
    def transform(self, image, size, crop):
        transform_list = []
        
        if size > 0:
            transform_list.append(transforms.Resize(size))
        
        if crop:
            transform_list.append(transforms.CenterCrop(size))
        
        transform_list.append(transforms.ToTensor())
        transform = transforms.Compose(transform_list)
        
        return transform(image)
    
    def process(self, content_path, style_path, output_path, content_size=512, 
                style_size=512, alpha=1.0, crop=True, preserve_color=False):
        try:
            # 初始化模型（如果尚未初始化）
            if not self.initialized:
                success, message = self.initialize_models()
                if not success:
                    return False, message, ""
            
            # 加载图片
            content = Image.open(content_path).convert('RGB')
            style = Image.open(style_path).convert('RGB')
            
            # 变换
            content_tensor = self.transform(content, content_size, crop).unsqueeze(0).to(self.device)
            style_tensor = self.transform(style, style_size, crop).unsqueeze(0).to(self.device)
            
            # 如果需要保持颜色，先处理风格图片
            if preserve_color:
                style_tensor = coral(style_tensor.squeeze(0), content_tensor.squeeze(0)).unsqueeze(0)
            
            # 提取特征
            with torch.no_grad():
                style_feats = self.encode_with_intermediate(self.vgg, style_tensor)
                content_feat = self.encode(self.vgg, content_tensor)
                
                # AdaIN
                t = adaptive_instance_normalization(content_feat, style_feats[-1])
                t = alpha * t + (1 - alpha) * content_feat
                
                # 解码
                output = self.decoder(t)
            
            # 保存结果
            output = output.squeeze(0).cpu()
            output = transforms.ToPILImage()(output.clamp(0, 1))
            output.save(output_path)
            
            return True, f"风格迁移完成，输出文件: {output_path}", output_path
        
        except Exception as e:
            import traceback
            return False, f"处理失败: {str(e)}\n{traceback.format_exc()}", ""
    
    def encode_with_intermediate(self, vgg, input):
        results = [input]
        vgg_layers = list(vgg.children())
        
        # 将VGG分为4个编码器部分，参考net.py中的划分
        enc_1 = nn.Sequential(*vgg_layers[:4])     # input -> relu1_1
        enc_2 = nn.Sequential(*vgg_layers[4:11])   # relu1_1 -> relu2_1
        enc_3 = nn.Sequential(*vgg_layers[11:18])  # relu2_1 -> relu3_1
        enc_4 = nn.Sequential(*vgg_layers[18:31])  # relu3_1 -> relu4_1
        
        # 按顺序逐层处理
        results.append(enc_1(results[-1]))
        results.append(enc_2(results[-1]))
        results.append(enc_3(results[-1]))
        results.append(enc_4(results[-1]))
        
        return results[1:]
    
    def encode(self, vgg, input):
        vgg_layers = list(vgg.children())
        
        # 只提取relu4_1
        enc_1 = nn.Sequential(*vgg_layers[:4])     # input -> relu1_1
        enc_2 = nn.Sequential(*vgg_layers[4:11])   # relu1_1 -> relu2_1
        enc_3 = nn.Sequential(*vgg_layers[11:18])  # relu2_1 -> relu3_1
        enc_4 = nn.Sequential(*vgg_layers[18:31])  # relu3_1 -> relu4_1
        
        input = enc_1(input)
        input = enc_2(input)
        input = enc_3(input)
        input = enc_4(input)
        
        return input