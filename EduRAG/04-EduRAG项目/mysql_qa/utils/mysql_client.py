# ===========================================
# 基于 mysql FQA系统的 mysql操作模块
# ===========================================
import pymysql
import pandas as pd
from base import Config, logger, get_abs_path


class MysqlClient:
    def __init__(self, use_db: bool = True):
        """
        :param use_db: 是否使用数据库
        """
        try:
            # 连接对象
            self.conn = pymysql.connect(
                host=Config.MYSQL_HOST,
                port=Config.MYSQL_PORT,
                user=Config.MYSQL_USER,
                password=Config.MYSQL_PASSWORD,
                charset='utf8mb4',
            )
            self.cur = self.conn.cursor()  # 游标对象
            self.table_name = Config.MYSQL_TABLE  # 表名
            self.db_name = Config.MYSQL_DB
            # 正常业务场景才切库；初始化建库前先不切
            if use_db:
                self.conn.select_db(Config.MYSQL_DB)
            else:
                # 创建数据库
                create_db_sql = f"""create database 
                        if not exists {self.db_name}"""
                self.cur.execute(create_db_sql)
                self.conn.commit()
                # 建好库后再切到该库
                self.conn.select_db(Config.MYSQL_DB)
            logger.info(
                f"✅ 连接数据库成功："
                f"{Config.MYSQL_HOST}:{Config.MYSQL_PORT}/{Config.MYSQL_DB}，"
                f"username:{Config.MYSQL_USER}")
        except Exception as e:
            logger.exception(f"❌ 连接数据库失败")
            raise e

    def create_table(self):
        """先删、再建表"""
        try:
            self.cur.execute(
                f"DROP TABLE IF EXISTS `{self.table_name}` ")

            create_sql = f"""
                CREATE TABLE `{self.table_name}` (
                    id INT AUTO_INCREMENT PRIMARY KEY,
                    subject_name VARCHAR(20),
                    question VARCHAR(1000),
                    answer VARCHAR(1000)
                ) ENGINE=InnoDB;
            """
            self.cur.execute(create_sql)
            self.conn.commit()  # 提交
            logger.info(f"✅ 创建表成功：{self.table_name}")
        except Exception as e:
            logger.exception(f"❌ 创建表失败")
            raise e

    def check_and_reconnect(self):
        """mysql连接会断开（网络波动、超时）
        检查并重连"""
        try:
            self.conn.ping()
        except:
            self.close()
            self.__init__()  # 重新初始化进行连接

    def insert_data(self, csv_path):
        """插入csv文件测试数据"""
        self.check_and_reconnect()  # 重连
        try:
            # 读取数据
            df = pd.read_csv(csv_path)
            data = df.values.tolist()  # [[一条数据], [], ...]
            insert_sql = (f"INSERT INTO `{self.table_name}` "
                          f"(subject_name, question, answer) "
                          f"VALUES (%s, %s, %s)")
            # 批量插入
            self.cur.executemany(insert_sql, data)
            self.conn.commit()
            logger.info(f"✅ 插入数据成功：{csv_path}")
        except Exception as e:
            logger.exception(f"❌ 插入数据失败")
            raise e

    def fetch_all_questions(self, table_name=Config.MYSQL_TABLE):
        """获取所有问题"""
        self.check_and_reconnect()  # 重连
        try:
            sql = f"SELECT question FROM `{table_name}`"
            self.cur.execute(sql)
            results = self.cur.fetchall()  # [(问题1str), (问题2str), ...]
            logger.info(f"✅ 获取所有问题成功：{len(results)}")
            return results
        except Exception as e:
            logger.exception(f"❌ 获取所有问题失败")
            raise e

    def fetch_answer(self, question: str):
        """根据问题字符串，获取对应的答案"""
        self.check_and_reconnect()  # 重连
        try:
            '''
            表名没有参数化
            sql = f"""SELECT answer 
            FROM `{Config.MYSQL_TABLE}` 
            WHERE question = %s"""
            self.cur.execute(sql, (question,)) # sql参数化
            '''
            # TODO 表名参数化
            safe_table = self.conn.escape_string(Config.MYSQL_TABLE)
            sql = f"""SELECT answer 
            FROM `{safe_table}` 
            WHERE question = %s"""

            self.cur.execute(sql, (question,))  # TODO 参数化
            result = self.cur.fetchone()  # (答案,)
            logger.info(f"✅ 获取答案成功：{question}")
            return result[0] if result else None
        except Exception as e:
            logger.exception(f"❌ 获取答案失败")
            raise e

    def close(self):
        """关闭连接"""
        self.cur.close()
        self.conn.close()

    def __del__(self):
        """对象回收时自动触发、静默处理"""
        try:
            self.close()
        except:
            pass


# 数据库初始化：建库、建表、插入测试数据
def database_init(
        csv_file_path='mysql_qa/data/JP学科知识问答.csv'
):
    # 先只连接服务器（此时 subjects_kg 可能还不存在）
    client = MysqlClient(use_db=False)

    # 创建表
    client.create_table()

    # 插入数据
    file_abs_path = get_abs_path(csv_file_path)
    client.insert_data(file_abs_path)


if __name__ == '__main__':
    # TODO 项目数据库初始化
    # database_init()

    # # 拓展： \U会报错，需要添加r就不报错了
    # #   让\就是自己这个反斜杠，而不是转义
    # pd.read_csv(r'C:\Users\xxx\Desktop\Stady\郑州AI2期\02-EduRAG项目\mysql_qa\data\JP学科知识问答.csv')

    # 测试
    client = MysqlClient()
    client.fetch_all_questions()
    print(client.fetch_answer(question='用上下文管理器实现函数运行时间的计算?'))
