print('测试➡️ 访问Redis数据库')
import redis
print(redis.__version__)


# 本地redis无密码
r = redis.Redis(
    host='192.168.88.101',  # 地址
    port=6379,  # 端口号
    password='123456',  # 密码
    db=0,  # 数据库编号 0-15
    decode_responses=True  # 自动bytes转str
)
# 测试是否连通
print(r.ping())  # 输出 True 就是连上了
# 查看 Redis 服务端版本（info() 返回服务端信息）
server_info = r.info('server')
print('Redis 服务端版本:', server_info.get('redis_version'))
print('Redis proto 协议:', server_info.get('proto_version'))

print('测试➡️ 访问Mysql数据库')
import pymysql
print(pymysql.__version__)


# 1. 连接数据库
conn = pymysql.connect(
    host="192.168.88.101",  # 数据库地址
    port=3306,  # 端口
    user="root",  # 用户名
    password="123456",  # 密码
    # database="test_db",   # 数据库名
    charset="utf8mb4"  # 编码
)
# 2. 获取游标（用来执行SQL）
cursor = conn.cursor()
# 3. 执行查询 SQL
sql = "show databases"
cursor.execute(sql)
# 4. 获取结果
results = cursor.fetchall()  # 取所有数据
# results = cursor.fetchone() # 取一条
# 打印结果，输出有数据库名字即成功
for row in results:
    print(row)
# 5. 关闭连接
cursor.close()
conn.close()

print('测试➡️ 访问Milvus数据库')
from pymilvus import MilvusClient

client = MilvusClient(uri="http://192.168.88.101:19530")
print(client.list_databases())  # 所有数据库的名字
print(client.get_server_version())  # Milvus 版本
