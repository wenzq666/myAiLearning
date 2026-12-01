"""
┌─────────────────────────────────────────────────────────────────┐
│                    QueryClassifier 函数调用关系                    │
└─────────────────────────────────────────────────────────────────┘

═══════════════ 初始化阶段 ═══════════════

  __init__()
     │
     └──► _load_model()
              │
              ├─ 有微调模型? ──► 加载 bert-query-classifier-500
              └─ 没有?     ──► 加载 bert-base-chinese 预训练模型


═══════════════ 训练阶段（_train_model 是总指挥）═══════════════

  _train_model()
     │
     ├─① _get_train_data_split()     读JSON → 80/20划分
     │       输出: train_texts, val_texts, train_labels, val_labels
     │
     ├─② _preprocess_data() ×2       文本→tensor, 标签→[0,1]
     │       输出: encodings, labels
     │
     ├─③ _create_dataset() ×2        编码+标签 → Dataset对象
     │       输出: train_dataset, val_dataset
     │
     ├─④ _get_training_args()        构造训练超参数对象
     │       输出: training_args
     │
     ├─⑤ _get_trainer()              组装Trainer(模型+数据+参数)
     │       输出: trainer
     │
     ├─⑥ trainer.train()             开练！
     │
     ├─⑦ model.save_pretrained()     保存模型+分词器
     │
     └─⑧ _evaluate_model()           用验证集评估
              │
              ├─ tokenizer()          编码验证文本
              ├─ _create_dataset()    构造Dataset
              ├─ Trainer.predict()    预测
              └─ classification_report() + confusion_matrix()


═══════════════ 推理阶段（项目实际调用的）═══════════════

  predict_category(query)       ← rag_system.py 调用这个
     │
     ├─ tokenizer(query)        文本→tensor
     ├─ model(**encoding)       前向推理
     ├─ torch.argmax()          取最高分类别
     └─ return "通用知识"/"专业咨询"


═══════════════ 一句话总结 ═══════════════

  训练时：_train_model 按 ①→⑧ 顺序串起所有子函数
  推理时：只用 predict_category，跟训练流程完全独立
"""



import os, json
import torch
import numpy as np
from transformers import BertTokenizer, BertForSequenceClassification
# TrainingArguments: 负责定义训练的各种参数和配置
#   比如: 训练多久, 用多大批次, 保存到哪等
#   相当于: 训练任务的说明书. 它是Trainer的"操作指南"
# Trainer: 负责实际执行训练任务
#   用模型, 数据, TrainingArguments的配置 跑训练
from transformers import Trainer, TrainingArguments
from sklearn.model_selection import train_test_split # 划分训练集、验证集
from sklearn.metrics import classification_report, confusion_matrix

from base import logger, Config

# TODO 定义QueryClassfier类:
#  封装BERT查询分类的完整流程
#  1. 加载预训练、微调模型
#  2. 处理数据
#     - 获取训练集、测试集
#     - 预处理 文本转张量，标签转[1,0]
#     - 组装Dataset数据集
#  3. 构建训练参数
#  4. 构建训练对象
#  5. 微调训练
#  6. 保存模型
#  7. 评估模型
#  8. 使用模型进行预测，实现检索的意图识别：
#     → 能够把输入进行分类：{"通用知识": 0, "专业咨询": 1}


class QueryClassifier:

    def __init__(self,
                 new_model_path=Config.BERT_QUERY_PATH):
        """初始化方法:
            配置模型路径, 加载分词器, 选择设备, 定义标签映射
        :param new_model_path: 模型保存的路径.
        """
        # 配置训练后模型路径
        self.new_model_path = new_model_path
        # 分词器
        self.tokenizer = BertTokenizer.from_pretrained(Config.BERT_PATH)
        # 预训练模型对象 在_load_model()方法中定义
        self.model = None
        # 训练器对象 在_get_trainer方法中定义
        self.trainer = None
        # 确定设备
        # self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.device = Config.DEVICE
        # 定义标签的映射关系 文本→数字
        self.label_map = {"通用知识": 0, "专业咨询": 1}
        # 加载模型
        self._load_model()


    def _load_model(self):
        """加载模型：从指定路径加载 微调模型, 若不存在则加载 预训练模型"""
        # 判断模型路径是否存在（判断是否存在已经训练过的新模型）
        if os.path.exists(self.new_model_path):
            # 加载已微调的模型
            self.model = BertForSequenceClassification.from_pretrained(
                self.new_model_path)
            self.model.to(self.device) # 模型指定使用的设备 gpu or cpu
            logger.info(f"已加载微调模型：{self.new_model_path}")
        else:
            # 加载预训练的模型
            self.model = BertForSequenceClassification.from_pretrained(
                Config.BERT_PATH, # 基座模型的路径
                # num_labels=len(self.label_map), # 标签的数量
            )
            self.model.to(self.device) # 模型指定使用的设备 gpu or cpu
            logger.info(f'已加载预训练模型：{Config.BERT_PATH}')

    def _test_INIT(self):
        print('测试 ➡️ 初始化功能：')
        print('使用训练的设备是：', self.device)
        print('预训练模型路径:', Config.BERT_PATH)
        print('新模型保存路径:', self.new_model_path)
        print('当前模型状态：', self.model)
        # 在输出的最后能看到 in_features=768 维, out_features=2 分两类

    # todo 1. --------数据预处理1. 获取 训练集、测试集--------
    def _get_train_data_split(
            self,
            data_file=Config.BERT_TRAIN_DATA):
        """获取训练集、测试集"""
        # 判断数据集文件是否存在，不存在直接报错
        if not os.path.exists(data_file):
            logger.error(f'数据集文件不存在：{data_file}')
            raise FileNotFoundError(f'数据集文件不存在：{data_file}')

        # 加载数据集：从json文件中获取查询文本、标签 → [dict]
        with open(data_file, 'r', encoding='utf8') as f:
            # 遍历每一行json，json.loads()转成dict，放到列表中
            data = [json.loads(value) for value in f.readlines()]

        # 提取文本和标签 [dict]-> [query_str], [label_str]
        texts = [item['query'] for item in data]
        labels = [item['label'] for item in data]

        # 划分训练集、验证集
        # random_state=42 随机种子，保证每次划分结果一致
        # test_size=0.2 验证集占比20%
        # 训练集文本、验证集文本、训练集标签、验证集标签
        # x_train x_test     y_train y_test
        train_texts, val_texts, train_labels, val_labels = train_test_split(
            texts, labels, test_size=0.2, random_state=42)

        return train_texts, val_texts, train_labels, val_labels

    def _test_GET_TRAIN_DATA_SPLIT(self):
        print('测试 ➡️ 获取训练集、测试集：')
        train_texts, val_texts, train_labels, val_labels = (
            self._get_train_data_split()
        )
        print('训练集文本数量：', len(train_texts))
        print('训练集标签数量：', len(train_labels))
        print('验证集文本数量：', len(val_texts))
        print('验证集标签数量：', len(val_labels))
        print('训练集文本前5行：', train_texts[:5])
        print('训练集标签前5行：', train_labels[:5])
        print('验证集文本前5行：', val_texts[:5])
        print('验证集标签前5行：', val_labels[:5])


    # todo 2. --------数据预处理2. 返回 文本编码和标签--------
    def _preprocess_data(self, texts, labels):
        """数据预处理：文本列表[str]→tensor; 标签字典→[0, 1]
        1. BERT-BASE-CHINESE构成的分词器对文本进行编码（分词, 截断, 填充）
        2. 将标签转换为数字
        :param texts: 待处理的文本列表 [str]
        :param labels: 文本对应的标签列表(通用知识 或 专业咨询) [str]
        :return:
            encodings: texts[str]→pytorch的张量
            labels: 标签字典→[0, 1]
        """
        # 文本编码：用bert-base-chinese构成的分词器
        encodings = self.tokenizer(
            texts, # 待处理的文本
            max_length=128, # 文本最大长度
            truncation=True, # 超过max_length长度就截断
            padding='max_length', # 不够max_length长度就填充
            return_tensors='pt' # 返回pytorch的张量
            # 如果不加return_tensors="pt"，返回list
            # pytorch张量类型可以直接进行训练
        )

        # 标签处理：文本标签转数字 [通用知识, 通用知识, 专业咨询, ..] → [0, 0, 1, ..]
        # self.label_map = {"通用知识": 0, "专业咨询": 1}
        labels = [self.label_map[label] for label in labels]

        # 返回编码和标签
        return encodings, labels

    def _test_PREPROCESS_DATA(self):
        print('测试 ➡️ 数据预处理：')
        texts = ["1024乘以768等于多少？", "专业咨询如何使用BERT进行分类？"]
        labels = ["通用知识", "专业咨询"]
        encodings, labels = self._preprocess_data(texts, labels)
        print('文本编码：', encodings) # dict
        print('标签：', labels) # 标签： [0, 1]


    # todo 3. --------数据预处理3. 返回 Dataset类型的数据集--------
    def _create_dataset(self, encodings, labels):

        # 定义DataSet类 继承Pytorch的DataSet
        class DataSet(torch.utils.data.Dataset):
            def __init__(self, encodings, labels):
                super().__init__() # 初始化
                self.encodings = encodings
                self.labels = labels

            def __len__(self): # 返回数据集长度的方法
                return len(self.labels)

            # 获取数据集的某个样本
            def __getitem__(self, idx):
                '''提取第idx条数据，添加张量形式的标签，返回字典'''
                item = {
                    'input_ids': self.encodings['input_ids'][idx],
                    'attention_mask': self.encodings['attention_mask'][idx],
                    'token_type_ids': self.encodings['token_type_ids'][idx],
                    'labels': torch.tensor(self.labels[idx])
                }
                return item

        # 返回DataSet类型的数据集
        return DataSet(encodings, labels)

    def _test_CREATE_DATASET(self):
        texts = ["1024乘以768等于多少？", "专业咨询如何使用BERT进行分类？"]
        labels = ["通用知识", "专业咨询"]
        encodings, labels = self._preprocess_data(texts, labels) #文本编码和标签
        dataset = self._create_dataset(encodings, labels)
        print('数据集长度：', len(dataset))
        print('数据集第一个样本：', dataset[0])
        # dataset[0] 调用的 DataSet.__getitem__ 函数
        '''{
            'input_ids': tensor([101, 2345, ..., 102]), # 只有第0条的输入tokensID
            'attention_mask': tensor([1, 1, ..., 1]),  # 只有第0条的注意力掩码
            'token_type_ids': tensor([0, 0, ..., 0]), # 只有第0条的句子边界标记
            'labels': tensor(0) # 只有第0条的标签
        }'''

    # todo 4. --------定义并返回训练参数对象--------
    def _get_training_args(self):
        # 配置训练参数，返回训练参数对象
        training_args = TrainingArguments(
            output_dir=self.new_model_path,  # todo 检查点、日志、最终模型的保存路径
            # 如果目录不存在，Trainer 会自动创建
            # 训练中断后，可以通过指向该目录进行断点续训
            num_train_epochs=3,  # todo 训练轮数 2-4即可 过大容易导致过拟合
            per_device_train_batch_size=8,  # todo 每次训练迭代时，送入GPU/CPU的样本数量
            # 如果多显卡并行 每个设备的样本数量
            # 比如4张卡 全局Batch Size就是 8*4=32
            # 显存不足时请调小此值
            per_device_eval_batch_size=16,  # todo 验证(每个设备的)批次大小
            # 验证阶段不需要计算梯度，显存占用较小
            # 比训练时的batch size更大以加快评估速度
            warmup_steps=20,  # todo 学习率预热步数
            # 训练前20步 学习率从0线性增加到默认的初始学习率。
            # 防止初期破坏预权重分布，避免初始震荡
            # learning_rate=2e-5                # todo 默认学习率5e-5，即 0.00005
            # 通常在 1e-5 到 5e-5 之间调整
            # 过高会破坏预训练权重，过低则收敛太慢
            weight_decay=0.01,  # todo 权重衰减系数（L2 正则化系数）
            # 限制模型参数变得过大，防止过拟合 通常都是0.01
            logging_steps=10,  # todo 每隔多少步保存一次日志
            eval_strategy="epoch",  # todo 评估频率 每轮训练结束后进行验证评估.
            save_strategy="epoch",  # todo 保存频率 每轮训练结束后, 保存模型检查点.
            # "no" 不进行评估
            # "steps" 每隔n步评估一次(需要参数eval_steps=n)
            load_best_model_at_end=True,  # todo 训练结束后加载验证集表现最好的模型.
            # 可以防止因为训练过度，保存频率>=评估频率才生效
            # eval_strategy必须设置为epoch或steps
            save_total_limit=1,  # todo 只保存一个检查点,即最优的模型,节省空间
            metric_for_best_model="eval_loss",  # todo 以验证集的损失作为最优模型的评判标准
            # 默认情况下Loss越小越好
            # 如果用准确率Accuracy作为指标 需要额外设置
            #   greater_is_better=True
            fp16=(True if self.device == 'cuda' else False),  # todo 是cuda就启用半精度训练
            # 显存占用减半 速度提升约2倍 通常不会损失精度
        )
        return training_args

    def _test_GET_TRAINING_ARGS(self):
        print('测试 ➡️ 查看完整的模型训练参数')
        training_args = self._get_training_args()
        print(training_args)


    # todo 5. --------定义并返回训练对象--------
    def _get_trainer(self, train_dataset, val_dataset, training_args):
        """构建并返回配置好的Trainer对象
        :train_dataset (torch.utils.data.Dataset): 用于模型微调的训练集
        :val_dataset (torch.utils.data.Dataset): 用于验证和监控模型过拟合情况的验证集
        :training_args :
        return: transformers.Trainer 模型训练器对象
        """
        # 自定义计算评估函数 返回准确率
        def compute_metrics(eval_pred):
            """计算评估指标（计算准确率）"""
            # 接收模型输出的预测分数 和 真实标签
            logits, labels = eval_pred
            # 从分数里选出最高分的类别标签当做预测结果
            # axis=-1 表示最后一个维度，即类别维度
            predictions = np.argmax(logits, axis=-1)
            # 对比预测结果和真实标签，计算准确率
            accuracy = (predictions == labels).mean()
            print(f"accuracy: {accuracy:.4f}")
            '''举例：
            预测分数 logits = [
                [1.2, -0.5],   # 第1条样本：类别0分1.2，类别1分-0.5
                [0.3, 2.1],    # 第2条样本：类别0分0.3，类别1分2.1
                [-0.8, 0.6]    # 第3条样本：类别0分-0.8，类别1分0.6
            ]
            predictions = [0, 1, 1]
            真实标签 labels = [0, 1, 0]
            np.argmax(logits, axis=-1) # 在每行（最后一维）取最大值下标
            predictions == labels # 逐一比对，返回[True, True, False] → [1, 1, 0]
            .mean() 求平均 (1+1+0)÷3≈0.667 # 66.7%
            最终返回 {"accuracy": 0.6667}
            '''
            return {"accuracy": accuracy}

        # 构建并返回Trainer对象
        trainer = Trainer(
            model=self.model,  # 微调的模型 要被训练的基础模型
            args=training_args,  # 训练参数
            train_dataset=train_dataset,  # 训练集
            eval_dataset=val_dataset,  # 验证集
            compute_metrics=compute_metrics  # 评估函数
        )

        return trainer # 返回训练器对象


    def _test_GET_TRAINER(self):
        print('测试 ➡️ 创建模型训练对象')
        train_texts = ["1024乘以768等于多少？", "专业咨询如何使用BERT进行分类？"]
        train_labels = ["通用知识", "专业咨询"]
        val_texts = ["1024乘以768等于多少？", "专业咨询如何使用BERT进行分类？"]
        val_labels = ["通用知识", "专业咨询"]
        # 文本编码和标签
        train_encodings, train_labels = self._preprocess_data(train_texts, train_labels)
        val_encodings, val_labels = self._preprocess_data(val_texts, val_labels)
        # 获取训练集和验证集对象
        train_dataset = self._create_dataset(train_encodings, train_labels)
        val_dataset = self._create_dataset(val_encodings, val_labels)
        # 获取训练参数对象
        training_args = self._get_training_args()
        # 获取训练器对象
        trainer = self._get_trainer(train_dataset, val_dataset, training_args)
        print(trainer)
        '''第一次运行测试函数会自动创建存放新微调模型的空目录，
        再次运行就会报错，因为文件夹里是空的——可以删除该空目录
        '''


    # todo 6. --------模型训练、评估--------
    def _train_model(self, data_file=Config.BERT_TRAIN_DATA):
        """训练模型、评估模型"""
        # todo 1. 数据集
        train_texts, val_texts, train_labels, val_labels = self._get_train_data_split(data_file)
        # todo 2. 文本转编码 标签转数字
        train_encodings, train_labels = self._preprocess_data(train_texts, train_labels)
        val_encodings, val_labels = self._preprocess_data(val_texts, val_labels)
        # todo 3. 构建Dataset类型的训练集和测试集
        train_dataset = self._create_dataset(train_encodings, train_labels)
        val_dataset = self._create_dataset(val_encodings, val_labels)
        logger.info(f'数据集加载完成，请稍候 ...')
        # todo 4. 创建训练参数对象
        training_args = self._get_training_args()
        # todo 5. 创建训练器对象
        trainer = self._get_trainer(train_dataset, val_dataset, training_args)
        # todo 6. 模型训练
        trainer.train()
        # todo 7. 保存模型
        self.model.save_pretrained(self.new_model_path)
        self.tokenizer.save_pretrained(self.new_model_path)
        logger.info(f'模型保存完成')
        # todo 8. 用验证集评估模型的准确率
        self._evaluate_model(val_texts, val_labels)


    def _evaluate_model(self, val_texts, val_labels):
        """用验证集评估模型性能
        :param val_texts: 待评估的文本列表(需要预测的输入文本)
        :param val_labels: 文本对应的真实标签列表(已转为数字形式), 0:通用知识, 1:专业咨询
        :return: 无,评估结果通过日志输出.
        """
        # 1. 文本进行分词编码
        encodings = self.tokenizer(
            val_texts,
            truncation=True,
            padding='max_length',
            max_length=128,
            return_tensors='pt' # 返回张量
        )
        logger.info('开始评估模型性能')

        # 2. 将编码后的文本 和 真实标签封装为PyTorch的 DataSet对象.
        dataset = self._create_dataset(encodings, val_labels)
        # 3. 打印数据集信息: 验证数据集长度和第一个样本格式是否正确.
        logger.info(f'输出数据集样本数量: {len(dataset)}')
        logger.info(f'输出第一个样本的格式(编码 + 标签): {dataset[0]}')

        # 4. 训练器对象 仅传入模型
        trainer = Trainer(model=self.model)

        # 5. 执行预测
        predictions = trainer.predict(dataset)

        # 6. 提示预测的标签
        pred_labels = np.argmax(predictions.predictions, axis=-1)

        # 7. 输出分类结果报告
        report = classification_report(
            val_labels, # 真实标签
            pred_labels, # 预测标签
            # 把数字转成中文名称, 方便阅读.
            target_names=['通用知识', '专业咨询']
        )
        logger.info(f'输出分类结果报告: {report}')

        # 8. 输出混淆矩阵: 显示模型对每个类别的预测能力.
        logger.info("输出混淆矩阵:")
        # sklearn.metrics.confusion_matrix
        logger.info(confusion_matrix(val_labels, pred_labels))

    # TODO 专门的评估模型的测试函数 和 self._evaluate_model函数效果一致
    # TODO 这个函数大概看看就行了 其实就是调用模型的过程
    def _test_EVALUATE_MODEL(self, random_state=42, test_size=0.2):
        """评估已训练模型的性能（使用划分的验证集）
        Args:
            random_state: 随机种子，默认为42，确保结果可复现
            test_size: 验证集比例，默认为0.2（20%）
        """
        print('评估 ➡️ 已训练模型的性能')
        # 加载测试数据
        with open(Config.BERT_TRAIN_DATA, 'r', encoding='utf-8') as f:
            data = [json.loads(line) for line in f.readlines()]
        texts = [item['query'] for item in data]
        labels = [item['label'] for item in data]

        # 划分训练集和验证集（与训练时保持一致）
        _, val_texts, _, val_labels = train_test_split(
            texts,  # 完整文本
            labels,  # 完整标签
            test_size=test_size,  # 验证集比例
            random_state=random_state  # 随机种子
        )

        print(f"使用随机种子: {random_state}")
        print(f"验证集比例: {test_size}")
        print(f"验证集大小: {len(val_texts)} 条")

        # 将字符串标签转换为数字标签
        # self.label_map == {"通用知识": 0, "专业咨询": 1}
        val_labels_numeric = [self.label_map[label] for label in val_labels]

        # 评估验证集
        self._evaluate_model(val_texts, val_labels_numeric)


    # todo 7. --------意图识别API--------
    def predict_category(self, query):
        """用训练好的模型对单个查询进行分类, 判断它是"通用知识", 还是"专业咨询"
        :param query: 用户输入的查询文本, 例如: 什么是AI?  我的保险怎么理赔?
        :return: 意图识别的分类结果, 要么是"通用知识", 否则是"专业咨询"
        """
        # 检查已训练好的模型是否加载
        if self.model is None:
            logger.error("模型未加载")
            return '通用知识' # 后续直接调用大模型回答query

        # 对输入查询的文本进行编码
        encoding = self.tokenizer(
            query, # 用户提问文本
            truncation=True,
            padding='max_length',
            max_length=128,
            return_tensors='pt'
        )
        # 将编码移到指定设备
        encoding = {k: v.to(self.device) for k, v in encoding.items()}
        # print(encoding)
        '''{
            'input_ids': tensor([[101, 2769, 4638,  ...]], device='cuda:0'),  # 文本的数字ID
            'attention_mask': tensor([[1, 1, 1, ...]], device='cuda:0')       # 注意力掩码
            'token_type_ids': tensor([[0, 0, 0, ...]], device='cuda:0')       # 句子标记
        }'''

        # 模型进行预测
        with torch.no_grad(): # 直接调用模型 不计算梯度
            # 进行分类预测并输出
            outputs = self.model(**encoding)
            # 提取预测结果 outputs.logits是预测分数
            prediction = torch.argmax(outputs.logits, dim=-1).item()

        # 根据预测结果返回类别
        reverse_label_map = {v: k for k, v in self.label_map.items()}
        # {"通用知识": 0, "专业咨询": 1} → {0: '通用知识', 1: '专业咨询'}
        # {0: '通用知识', 1: '专业咨询'}[0] → 通用知识
        # {0: '通用知识', 1: '专业咨询'}[1] → 专业咨询
        return reverse_label_map[prediction]

    def _test_PREDICT_CATEGORY(self):
        print('测试➡️ 查询问题的意图识别')
        # 测试分类
        queries = [
            "768除以12是多少？",  # 通用知识
            "学习AI大模型课程就业薪资多少？",  # 专业咨询
            "什么是机器学习？",  # 通用知识
            "如何申请教育贷款？",  # 专业咨询
        ]
        query_classify = QueryClassifier()
        for q in queries:
            result = query_classify.predict_category(q)
            print(f"查询: {q}")
            print(f"分类: {result}\n")



if __name__ == '__main__':
    query_classify = QueryClassifier()
    print('测试开始 ... ')

    '''初始化'''
    # query_classify._test_INIT()

    '''训练集 验证集'''
    # query_classify._test_GET_TRAIN_DATA_SPLIT()

    # '''文本编码成数字(列号)'''
    # query_classify._test_PREPROCESS_DATA()

    # '''构建数据集'''
    # query_classify._test_CREATE_DATASET()

    # '''模型训练参数'''
    # query_classify._test_GET_TRAINING_ARGS()

    # '''模型训练对象'''
    # query_classify._test_GET_TRAINER()

    '''模型训练、评估'''
    # query_classify._train_model()

    '''意图识别：预测问题类别'''
    query_classify._test_PREDICT_CATEGORY()







































