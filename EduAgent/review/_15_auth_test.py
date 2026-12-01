# run_auth.py（临时，仅用于本节测试）
import uvicorn
from fastapi import FastAPI
from backend.api.v1.auth import router

app = FastAPI()
app.include_router(router)



if __name__ == '__main__':
    uvicorn.run(app, host="127.0.0.1", port=8088)