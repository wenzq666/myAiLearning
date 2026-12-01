from pymilvus import MilvusClient

# milvus连接客户端对象
client = MilvusClient("http://192.168.88.128:19530")

# 所有数据库的名字
print(client.list_databases())


if 'db1' not in client.list_databases():
    # 创建数据库
    client.create_database('db1')
else:
    client.use_database('db1') # 使用数据库
print(client.list_databases())

# 删除数据库
# client.drop_database('db1')
# print(client.list_databases())

