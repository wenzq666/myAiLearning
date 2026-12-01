import os

import uvicorn
from fastapi import FastAPI, Depends
from pydantic import BaseModel, Field
import asyncio
import json
from sse_starlette.sse import EventSourceResponse
app = FastAPI(title="EduAgent Demo")

@app.get("/health")
async def health_check():
    return {"status": "ok"}



class LoginRequest(BaseModel):
    username: str = Field(..., description="用户名或邮箱")
    password: str = Field(..., description="密码")

# 响应模型：我们会返回的数据长这样
class TokenResponse(BaseModel):
    access_token: str
    token_type:   str = "bearer"
    role:         str

@app.post("/login", response_model=TokenResponse)
async def login(req: LoginRequest):           # 参数类型是 Pydantic 模型
    # req 已经是解析并校验好的对象，直接用 req.username / req.password
    if req.username == "student01" and req.password == "Student@123456":
        return TokenResponse(access_token="fake-token-abc", role="student")
    return {"access_token": "", "token_type": "bearer", "role": "guest"}


# @app.get("/reviews/{review_id}")
# async def get_review(review_id: str):
#     return {"review_id": review_id, "status": "completed"}
# 访问 GET /reviews/abc-123 → review_id 自动等于 "abc-123"


# @app.get("/reviews")
# async def list_reviews(page: int = 1, size: int = 10):
#     return {"page": page, "size": size}
# 访问 GET /reviews?page=2&size=20 → page=2, size=20
# 不传则用默认值 page=1, size=10



async def get_db():
    return {'id':'001'}

async def get_current_user():
    return {'user_id':'001','user_name':'z'}

@app.get("/my-reviews")
async def my_reviews(
    db = Depends(get_db),                       # 自动注入数据库会话
    current_user: dict = Depends(get_current_user),  # 自动注入当前用户（顺便完成鉴权）
):
    # 走到这里，说明用户已登录，且 db 已就绪
    return {"user": current_user["user_id"], "data": "...", 'db':db["id"]}

@app.post("/chat/stream")
async def chat_stream():
    async def event_generator():
        answer = "装饰器是一种包装函数的语法。"
        for char in answer:                       # 模拟逐字生成
            await asyncio.sleep(0.1)
            # 每个事件是一个字典，data 里放 JSON 字符串
            yield {"data": json.dumps({"type": "token", "content": char},ensure_ascii=False)}
        yield {"data": json.dumps({"type": "done"})}   # 结束标志

    return EventSourceResponse(event_generator())

from fastapi import HTTPException




async def find_review(review_id):
    if review_id == '001':
        return None
    return review_id

@app.get("/reviews/{review_id}")
async def get_review2(review_id: str):
    review = await find_review(review_id)     # 伪代码
    if review is None:
        raise HTTPException(status_code=404, detail="审查记录不存在")
    return review



if __name__ == '__main__':
    print()
    # uvicorn _08_fastapi:app --reload --host 127.0.0.1 --port 8000














