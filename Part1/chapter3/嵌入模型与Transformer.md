# 嵌入模型与 Transformer

在学习 Transformer 和向量检索时，“Embedding”这个词很容易造成混淆。它至少有两个常见含义：一个是 Transformer 内部的输入嵌入层，另一个是嵌入模型最终输出的语义向量。二者都把某种对象变成向量，但它们所处的位置、作用和训练目标并不相同。

## 1. Transformer 中的 Embedding 层

原始 Transformer 是为机器翻译任务提出的。输入句子不能直接进入 Encoder，因为神经网络只能处理连续数值，不能直接处理文字。因此，文本会先经过分词器变成 token id，再由 Embedding 层转成向量。

```text
文本
-> tokenizer
-> token ids
-> input embedding
-> positional encoding
-> Transformer Encoder
```

例如一句话被分成若干 token：

```text
"向日葵花田" -> [1024, 2031, 9981]
```

这些 token id 只是离散编号，本身没有可计算的语义距离。Embedding 层的作用类似查表，把每个编号映射成一个连续向量：

```text
1024 -> [0.12, -0.03, ...]
2031 -> [0.44,  0.18, ...]
9981 -> [-0.22, 0.09, ...]
```

这一步得到的是每个 token 的初始向量表示。它是 Transformer 的输入准备步骤，还不是我们在检索系统中拿来计算相似度的“句向量”或“文档向量”。

## 2. Encoder 的“理解”

Encoder 并不是简单地保存 token 向量，而是通过多层 self-attention 和前馈网络，让每个 token 的表示吸收上下文信息。

同一个词在不同句子中可能含义不同：

```text
苹果发布了新手机
我吃了一个苹果
```

在进入 Encoder 之前，“苹果”的 token embedding 可能相同；经过 Encoder 之后，它的上下文表示会发生变化。第一句中的“苹果”更接近公司，第二句中的“苹果”更接近水果。

因此，Encoder 的“理解”可以理解为：把静态的 token 初始向量，变成带有上下文含义的 token 表示。

```text
input token embeddings
-> Transformer Encoder
-> contextual token representations
```

在原始翻译模型中，Encoder 的输出会交给 Decoder。Decoder 根据这些上下文表示，一步步生成目标语言句子。

```text
英文句子
-> Encoder
-> 上下文表示
-> Decoder
-> 中文句子
```

这里 Encoder 的目标不是输出一个用于相似度计算的向量，而是为后续翻译生成提供信息。

## 3. 嵌入模型输出的 Semantic Embedding

向量检索中常说的“嵌入模型”，不是指 Transformer 里的 input embedding 层，而是一个完整模型。它接收文本、图片或视频，输出一个可以代表整体语义的向量。

文本嵌入模型的典型流程是：

```text
文本
-> tokenizer
-> input embedding
-> Transformer layers
-> pooling / projection
-> normalize
-> semantic embedding
```

最后得到的 semantic embedding 才是检索和相似度计算中使用的向量：

```text
"向日葵花田" -> [0.13, -0.27, ..., 0.04]
```

这个向量代表的是整段输入的语义，而不是某一个 token 的初始表示。它通常会被用于：

- 文本相似度计算
- 语义检索
- RAG 召回
- 聚类
- 分类特征
- 图文或多模态匹配

## 4. 两种 Embedding 的核心区别

Transformer 内部的 embedding 层，是模型的输入层。它把离散 token id 转成连续向量，使后续神经网络可以处理文本。

嵌入模型输出的 embedding，是完整模型处理后的结果。它把一段文本、一张图片或一组多模态内容压缩成一个整体语义向量，方便进行相似度比较。

可以用“小 embedding”和“大 embedding”来区分：

```text
小 embedding:
token id -> token vector
属于模型内部的输入准备步骤

大 embedding:
文本/图片/视频 -> semantic vector
属于完整嵌入模型的最终输出
```

二者的关系如下：

```text
嵌入模型内部：

输入内容
  ↓
tokenize / image preprocess
  ↓
input embedding / patch embedding
  ↓
Transformer layers
  ↓
pooling / projection
  ↓
semantic embedding
```

其中 input embedding 是模型内部的一层，而 semantic embedding 是模型最终交给用户使用的输出。

## 5. 嵌入模型和 Encoder-only Transformer

传统文本嵌入模型通常可以理解为：

```text
Encoder-only Transformer + pooling/projection
```

例如 BERT、bge、E5、GTE 这类模型，常见结构是：

```text
文本
-> tokenizer
-> token embedding
-> Encoder-only Transformer
-> pooling
-> normalize
-> sentence embedding
```

Encoder-only 模型适合做语义表示，是因为它可以双向阅读输入。每个 token 都能同时关注左右上下文，因此很适合理解整段文本，并把它压缩成一个稳定的语义向量。

不过，不能把所有嵌入模型都等同于 Encoder-only Transformer。现代嵌入模型有多种实现路线：

- Encoder-only 模型：如 BERT、bge、E5、GTE，常用于文本检索和相似度任务。
- Decoder-only 模型改造：一些基于 LLaMA、Qwen、Mistral 的模型也可以通过 pooling、最后 token 表示或专门训练输出 embedding。
- Encoder-decoder 模型：如 T5 系模型，可以使用 encoder 侧表示构造 embedding。
- 多模态嵌入模型：如 CLIP、Qwen3-VL-Embedding，通常包含视觉编码、文本编码、多模态融合和投影层。

因此，更准确的说法是：

```text
嵌入模型是一类把输入映射到语义向量空间的模型。
Encoder-only Transformer 是实现嵌入模型的一种经典方式，但不是唯一方式。
```

## 6. 训练目标的差异

原始翻译 Transformer 的 Encoder 服务于生成任务。它学习如何表示源语言句子，以便 Decoder 能生成目标语言翻译。

嵌入模型服务于相似度任务。它的训练目标通常是让语义相近的内容在向量空间中更接近，让语义不相关的内容距离更远。

```text
翻译模型：
输入句子 -> Encoder 表示 -> Decoder 生成翻译

嵌入模型：
输入内容 -> semantic embedding -> 相似度计算 / 检索 / 聚类
```

所以，二者都可以说在某种意义上“理解”输入，但这种理解被用于不同目标。翻译模型的理解是为了生成，嵌入模型的理解是为了比较。

## 7. 小结

Transformer 架构中确实有 embedding 模块，只是它常常被画得很小，或者在简化图里被省略。这个模块负责把 token id 变成 token 向量，是模型内部的输入层。

向量检索中的嵌入模型则是一个完整模型。它不仅包含输入 embedding 层，还包含 Transformer 主体、pooling、projection 和归一化等步骤，最终输出一个可以用于相似度计算的语义向量。

最重要的区分是：

```text
Input Embedding 是输入零件。
Embedding Model 的输出向量是最终产品。
```

