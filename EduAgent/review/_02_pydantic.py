from pydantic import BaseModel, Field


class EduHistory(BaseModel):
    startTime : str = Field(description="开始时间")
    school : str = Field(description="学校")

class Student(BaseModel):
    name : str = Field(description="姓名")
    age : int
    hobby : list = Field(default=[],description="爱好")
    edu : list[EduHistory] = Field(description="教育经历", default_factory=list)


edu1 = EduHistory(startTime='2021-06', school='北大')
edu2 = EduHistory(startTime='2022-06', school='清华')

# stu = Student(name = "name", age = 1)
#
# # print(type(stu.age))
# # stu.hobby = ['唱','跳']
# # print(stu.hobby)
# stu.hobby.append('rap')
# print(stu.hobby)
#
# stu2 = Student(name = "name2", age = 1)
# # stu2.hobby = ['aaa']
# print(stu2.hobby)


# stu.edu.append(edu1)
# stu.edu.append(edu2)
# print(stu)
# print(stu.model_dump())

# st = {'name': 'zhangsan', 'age': 1, 'hobby': [], 'edu': [{'startTime': '2021-06', 'school': '北大'}, {'startTime': '2022-06', 'school': '清华'}]}
# stu1 = Student(**st)
# print(stu1)






