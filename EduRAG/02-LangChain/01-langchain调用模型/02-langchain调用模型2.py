# langchain_community
from langchain_community.llms.tongyi import Tongyi
import os
from dotenv import load_dotenv

load_dotenv()

# 模型来自：https://bailian.console.aliyun.com/cn-beijing?tab=model#/model-market
model = Tongyi(
    # base_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
    model="qwen-plus",
    api_key=os.environ.get("AliApiKey"),
    # 4. 最大生成字数（token ≈ 750汉字/英文单词）
    max_tokens=200,
    # 5. 温度系数（控制回答随机性）
    # 0：最严谨、固定、不随机、适合问答 / 总结 / 任务
    # 0.7：平衡
    # 1.0：最发散、最有创意、适合写文案、故事、笑话
    temperature=1
)

# 调用invoke向模型提问
res = model.invoke(input="你是谁呀能做什么？")

print(res)