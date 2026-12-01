from transformers import AutoModel
model_path = 'E:\itcast\python\EduAgent\models\classifier\/finetune_v2'
model = AutoModel.from_pretrained(model_path)
total_params = sum(p.numel() for p in model.parameters())
print(f"总参数量: {total_params:,} ({total_params/1e6:.1f}M)")