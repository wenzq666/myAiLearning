import redis, json
from base import Config, logger


class RedisClient:
    def __init__(self):
        try:
            self.client = redis.Redis(
                host=Config.REDIS_HOST,
                port=Config.REDIS_PORT,
                password=Config.REDIS_PASSWORD,
                db=Config.REDIS_DB,
                decode_responses=True  # 默认是bytes，设置成True，则返回字符串
            )
            logger.info(f"✅ Redis连接成功："
                        f"{Config.REDIS_HOST}:"
                        f"{Config.REDIS_PORT}")
        except Exception as e:
            logger.exception(f"❌ Redis连接失败")
            raise e

    def set_data(self, key: str, value):
        """存储数据到redis
        1. Redis不能存Python稍微复杂点的数据类型→必须先json.dumps转字符串
        2. json.dumps(xxx, ensure_ascii=False) →
            2.1 字典dict ➔ JSON对象{}。字典的键必须是字符串
            2.2 列表list/元组tuple ➔ JSON数组[]
            2.3 字符串str ➔ JSON字符串
            2.4 数字int/float) ➔ JSON数字，支持正负数、小数等
            2.5 布尔值True/False ➔ JSON小写布尔值true/false
            2.6 空值None ➔ JSON空值null
        3. 参数ensure_ascii=False，让中文不乱码
            关闭默认的“非ASCII字符自动转义”
                json.dumps({"name": "张三"}) →
                    '{"name": "\u5f20\u4e09"}'
                json.dumps({"name": "张三"}, ensure_ascii=False) →
                    '{"name": "张三"}'
        4. 可以用 json.loads(xxx) 还原
        """
        try:
            self.client.set(
                name=key,
                value=json.dumps(value, ensure_ascii=False),
                ex=Config.REDIS_TTL  # 过期时间，秒
            )
            logger.info(f"✅ 存储数据成功：{key}")
        except Exception as e:
            logger.exception(f"❌ 存储数据失败")
            raise e

    def get_data(self, key: str):
        """获取数据"""
        try:
            value = self.client.get(key)
            if value:
                logger.info(f"✅ 获取数据成功：{key}")
                return json.loads(value)
            else:
                logger.info(f"❌ 获取数据失败：{key}")
                return None
        except Exception as e:
            logger.exception(f"❌ 获取数据失败")
            raise e

    def set_answer(self, query: str, answer: str):
        """存储一个问题的答案到redis"""
        try:
            self.client.set(
                name=f'answer:{query}',
                value=answer,
                ex=Config.REDIS_TTL  # 过期时间，秒
            )
            logger.info(f"✅ 存储答案成功：{query}")
        except Exception as e:
            logger.exception(f"❌ 存储答案失败")
            raise e

    def get_answer(self, query: str):
        """获取一个问题的答案"""
        try:
            answer = self.client.get(f'answer:{query}')
            if answer:
                logger.info(f"✅ 获取答案成功：{query}")
                return answer
            else:
                logger.info(f"❌ 获取答案失败：{query}")
                return None
        except Exception as e:
            logger.exception(f"❌ 获取答案失败")
            raise e

    def clear_all_data(self):
        """清空缓存数据"""
        try:
            self.client.flushdb()
            logger.info(f"✅ 清空缓存数据成功")
        except Exception as e:
            logger.exception(f"❌ 清空缓存数据失败")
            raise e

    def __del__(self):
        try:
            self.client.close()
        except:
            pass


if __name__ == '__main__':
    # 测试
    RedisClient()
    # RedisClient().clear_all_data()
    RedisClient().set_answer('1+1', '2')
    # print(RedisClient().get_answer('1+1'))
    RedisClient().set_data('1+1', '2')
    # print(RedisClient().get_data('1+1'))
