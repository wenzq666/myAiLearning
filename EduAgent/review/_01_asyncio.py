import asyncio
import time


# def runapp(name, seconds):
#     print(f"{name}开始执行")
#     time.sleep(seconds)
#     print(f"{name}执行结束")
#
# start = time.time()
# runapp("A",2)
# runapp("B",3)
# runapp("C",4)
# print(f"同步执行了：{time.time() - start} s")
#
#
#
# async def runapp2(name, seconds):
#     print(f"{name}开始执行")
#     await asyncio.sleep(seconds)
#     print(f"{name}执行结束")
#
#
# async def main():
#     starts = time.time()
#     await asyncio.gather(
#         runapp2("D", 2),
#         runapp2("E", 3),
#         runapp2("F", 4)
#     )
#     print(f"异步执行了：{time.time() - starts} s")
#
# asyncio.run(main())
#
#
#
# async def main2():
#     loop = asyncio.get_running_loop()
#     await loop.run_in_executor(None, runapp, "G", 3)
#
# asyncio.run(main2())


async def load_model():
    print("开始加载模型……")
    await asyncio.sleep(3)          # 模拟耗时 IO
    print("模型加载完成")
    return "MODEL"

async def handle_requests(model):
    for i in range(3):
        print(f"处理请求 {i}（用着 {model}）")

        await asyncio.sleep(2)

async def main():

    model_task = asyncio.create_task(load_model())   # 后台加载，不阻塞

    start = time.time()
    model = await model_task                          # 需要时再等它
    print(f'加载耗时：{time.time() - start}')

    await handle_requests(model)


asyncio.run(main())