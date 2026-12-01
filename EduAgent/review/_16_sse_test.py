from collections.abc import AsyncIterable
from time import sleep

import uvicorn
from fastapi import FastAPI
from fastapi.sse import EventSourceResponse

app = FastAPI()

@app.get("/stream", response_class=EventSourceResponse)
async def stream_data() -> AsyncIterable[dict]:
    for i in range(5):
        sleep(1)
        yield {"message": f"Event {i}"}



if __name__ == '__main__':
    uvicorn.run(app, host='127.0.0.1', port=8088)