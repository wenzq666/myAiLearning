from langchain_community.chat_models.tongyi import ChatTongyi
from base import logger, Config

# 全局单例：保证整个项目只创建一个LLM对象
_llm_instance = None


def get_llm():
    """获取云上LLM大模型对象(单例模式, 全局只创建一次)
    :return: ChatTongyi 大模型对象
    """
    global _llm_instance # 声明要修改使用全局变量 _llm_instance
    # 如果全局变量 _llm_instance 为 None，则创建一个
    if _llm_instance is None:
        # 创建一个ChatTongyi对象
        _llm_instance = ChatTongyi(
            api_key=Config.DASHSCOPE_API_KEY,
            # api_key=Config.DASHSCOPE_API_KEY,
            model=Config.LLM_MODEL,
            # model='deepseek-v4-flash-0731',
            temperature=0.1,
            # base_url="https://ws-si23s1gje1hf1j5w.cn-beijing.maas.aliyuncs.com/compatible-mode/v1"
        )
        logger.info(f'LLM实例已创建: model={Config.LLM_MODEL}')
    return _llm_instance


if __name__ == '__main__':
    print(get_llm().invoke("中文"))