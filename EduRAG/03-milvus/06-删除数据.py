from pymilvus import MilvusClient



def get_count(COLLECTION_NAME):
    client.flush(collection_name=COLLECTION_NAME)
    # 查询所有数据的 id
    result = client.query(
        collection_name=COLLECTION_NAME,
        filter="id >= 0",  # 假设 id 都是正数，以此匹配所有行
        output_fields=["id"]       # 只查 id 字段，节省网络带宽
    )

    # 计算返回列表的长度
    real_count = len(result)
    print(f"当前集合真实存活数据量: {real_count}")






if __name__ == '__main__':

    client = MilvusClient(uri="http://192.168.88.128:19530")
    client.use_database('my_study') # 使用数据库
    COLLECTION_NAME = 'LangChainCollection'
    get_count(COLLECTION_NAME)

    # 单条删除 基于id
    client.delete(collection_name=COLLECTION_NAME,
                  filter="id == 469594852634635956")
    get_count(COLLECTION_NAME)

    # 范围删除
    client.delete(collection_name=COLLECTION_NAME,
                  filter="id in [2, 3, 4]")
    # 精确匹配字符串删除
    client.delete(collection_name=COLLECTION_NAME,
                  filter='genre == 1')

    # 数值比较与组合条件删除，2010年之前且时长大于 150 分钟
    client.delete(collection_name=COLLECTION_NAME,
                  filter="release_year < 2010 and duration_minutes > 150")

    # todo 刷新并重新加载，使修改对搜索立即生效
    client.flush(collection_name=COLLECTION_NAME)
    client.load_collection(COLLECTION_NAME)

    # todo 【查看删除后的数据情况可以去Attu页面查看】
    # get_collection_stats 是查看集合中写操作的总数！
    # print(client.get_collection_stats(COLLECTION_NAME))
    get_count(COLLECTION_NAME)