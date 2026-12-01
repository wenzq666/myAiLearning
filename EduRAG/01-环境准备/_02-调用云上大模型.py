from openai import OpenAI
import os

# 读取环境变量中的 API Key ，先关闭pycharm再重新打开！
api_key = os.getenv("DASHSCOPE_API_KEY")
# 创建 AI 客户端，连接【阿里云百炼】服务
client = OpenAI(
    api_key=api_key,  # 阿里云百炼的密钥，用来验证你的身份
    base_url="https://dashscope.aliyuncs.com/compatible-mode/v1",
)
# 定义对话内容：给AI设定角色 + 用户提问
messages = [
    {"role": "system", "content": "你是一个资深的中国东北说唱歌词作者"},
    {"role": "user", "content": "即兴来一段100字以内的说唱歌词"},
]
# 调用阿里云百炼大模型，生成回答
completion = client.chat.completions.create(
    model="qwen-plus",  # 使用的模型名称
    messages=messages,  # 把角色设定 + 问题 传给AI
    stream=True  # 开启流式输出（实时显示文字）
)
# 循环读取流式返回的每一段文字
for chunk in completion:
    # flush=True：强制立即打印，实现实时流畅效果
    print(chunk.choices[0].delta.content, end="", flush=True)
