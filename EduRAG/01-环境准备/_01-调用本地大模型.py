from openai import OpenAI

# 创建一个客户端连接对象，连接到【本地 Ollama 服务】
client = OpenAI(
    api_key='ollama',  # 不需要真实密钥，随便填一个字符串就行
    base_url="http://localhost:11434/v1"  # Ollama 本地服务地址（固定写法）
)

messages = [
    {"role": "system", "content": "你是一个资深的中国东北说唱歌词作者"},
    # user：用户真正的提问
    {"role": "user", "content": "即兴来一段100字以内的说唱歌词"},
]

# 调用大模型生成回答
completion = client.chat.completions.create(
    model="qwen2.5:7b",  # 你本地 Ollama 里运行的模型名称
    messages=messages,  # 把上面设定的角色+问题传给模型
    stream=True  # 开启流式输出（关键！）
)
print('completion--->', completion)
# 循环读取流式返回的每一段内容
for chunk in completion:
    # flush=True：立即打印，不缓存，实现实时输出效果
    print(chunk.choices[0].delta.content, end="", flush=True)