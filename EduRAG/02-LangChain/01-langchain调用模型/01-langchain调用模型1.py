from langchain_openai import ChatOpenAI  # 导入 LangChain 对接 OpenAI 格式大模型的工具
import os  # os.environ.get(xxx) 用来读取系统环境变量
from dotenv import load_dotenv

load_dotenv()

print(os.environ.get('AliApiKey'))

# 实例化模型 = 创建一个可以调用 AI 的对象
model = ChatOpenAI(
    # 1. 大模型的接口地址（必须填对SDK掉用户配置）
    # 从这里获取 https://bailian.console.aliyun.com/cn-beijing?tab=api#/api/?type=model&url=3016807
    base_url='https://dashscope.aliyuncs.com/compatible-mode/v1',
    # 2. 你要用的模型名称（阿里云通义千问）
    model='qwen3.7-plus',
    # 3. API 密钥（你的账号密码）
    # api_key='sk-f*****************************k',
    # 从环境变量中获取密钥
    openai_api_key=os.environ.get('AliApiKey'),
    # 4. 最大生成字数（1000token ≈ 750汉字/英文单词）
    max_tokens=1000,
    # 5. 温度系数（控制回答随机性）
    # 0：最严谨、固定、不随机、适合问答 / 总结 / 任务
    # 0.7：平衡
    # 1.0：最发散、最有创意、适合写文案、故事、笑话
    temperature=0,
    streaming=False    # 是否流式输出
)

# 调用 AI，发一句话过去
result = model.invoke("帮我讲个笑话吧")
# 打印 AI 回答的内容
print(result.content)