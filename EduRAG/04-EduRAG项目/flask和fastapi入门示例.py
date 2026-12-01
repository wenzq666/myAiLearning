# Flask 同步阻塞示例
from flask import Flask
import time

app = Flask(__name__)

@app.route('/cook_sync')
def cook_sync():
    print("开始做菜A...")
    # 模拟慢IO：调用LLM、查询数据库、外部接口等待
    time.sleep(5)
    print("菜A做好了!")
    return "菜A 完成"

# ----------------------------------------------

# FastAPI 异步非阻塞示例
from fastapi import FastAPI
import asyncio

app = FastAPI()

@app.get('/cook_async')
async def cook_async():
    print("开始做菜A(异步)...")
    # await 让出事件循环，等待期间服务可处理其他请求
    await asyncio.sleep(5)
    print("菜A(异步)做好了!")
    return "菜A(异步) 完成"