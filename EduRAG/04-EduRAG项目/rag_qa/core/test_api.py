import os
from openai import OpenAI


client = OpenAI(
    api_key="sk-ws-H.EHDXMPI.nFVp.MEYCIQDIbpHTr5OtAJdb6Wz-kQ_zfW8RYUvTFKEEZ2sn61YGlQIhALDweb8hYk4Xrw3mnCQ5VuF9IPOp5Z9mJUfHDBg4u-k_",
    base_url="https://ws-si23s1gje1hf1j5w.cn-beijing.maas.aliyuncs.com/compatible-mode/v1",
)
completion = client.chat.completions.create(
    model="qwen3.8-max",
    messages=[{'role': 'user', 'content': '你是谁？'}]
)
print(completion.choices[0].message.content)