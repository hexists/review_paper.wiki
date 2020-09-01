[Spelling Error Correction with Soft-Masked BERT](https://www.aclweb.org/anthology/2020.acl-main.82.pdf)
-----

Spelling Error Correction과 관련된 논문을 공유 받아 정리합니다. 주로 하는 업무가 Correction인데, 그동안 너무 소홀했던 건 아닌지 반성과 함께 논문 내용을 정리했습니다. BERT를 Correction에서 사용하기 위해 pre-trained model의 근본적인 문제를 Soft Masked라는 개념으로 해결한 부분이 이 논문의 contribution 입니다.

## 1. Introduction

Spelling Error Correction은 search, OCR, essay scoring 등 많은 NLP Application에서 중요합니다.  
본 논문에서는 **Chinese spelling error correction (CSC) at character-level**을 다룹니다.  
Spelling Error Correction은 매우 도전적인 과제인데, human-level language understanding ability를 필요로 하기 때문입니다.  

2개의 도전 과제를 Table1을 통해 살펴봅니다.    

![Table1](https://github.com/hexists/review_paper/blob/master/imgs/SMBert_table1.png)

1) **world knowledge**  
  (world knowledge is needed for spelling error correction.)
  첫번째 문장에서 "字(자)"의 오타인 "子(자)"는 사람이라면 world knowledge를 통해 교정할 수 있습니다.  
  ```
  金子塔: golden tower, 金字塔: pyramid
  ```

2) **inference**  
   (sometimes inference is also required.)  
  두번째 문장에서 4번째 글자인 "生(생)"의 오타인 "胜(승)"은 실제로는 "求(胜)欲 (desire to win)"으로 더 많이 쓰이지만, 여기서는 求生欲 (desire to survive)가 맞는 표현입니다.  
  (In fact, 胜 and the surrounding characters form a new valid word 求胜欲 (desire to win), rather than the intended word 求生欲 (desire to survive).)

## Related Works

1. Zhang et al. (2015)은 pipline 모델을 제안했습니다.  
  - error detection
  - candidate generation
  - final candidate selection using traditional machine learning.

2. Wang et al. (2019)은 Seq2Seq을 활용한 모델을 제안했습니다.  
  - Seq2Seq model with copy mechanism which transforms an input sentence into a new sentence with spelling errors corrected.

3. Hong et al. (2019)은 character-level BERT를 활용한 모델을 제안했습니다.  
  - pre-trained BERT에 spell error가 포함된 데이터로 fine-tunned 후, 모델이 정타를 예측
  - BERT가 언어를 이해하는 능력이 있기에 강력한 방법임


본 논문에서는 B**ERT를 활용한 모델의 성능이 더 향상될 수 있다**고 합니다.  
왜냐하면, error detection이 충분히 높지 않아 error를 더 찾을 수 있다면 right correction을 더 만들 수 있다고 합니다.  
pre-training BERT에서 15%만 masked되어, masked tokens 분포의 일부만 배우고, 교정하지 않는 경우가 있기 때문이라고 합니다.  
이러한 현상은 spelling error correction과 같은 task에서 BERT를 사용할 때 나타날 수 있는 **근본적인 과제**라고 합니다.  

## Soft-Masked BERT(맛보기)

본 논문에서는 **Soft-Masked BERT**를 제안합니다. 이 모델은 **2개의 network**로 구성되어 있습니다.  

- **a detection network**: Bi-GRU network, 각 위치에서의 에러 확률을 예측합니다.  
  (predicts the probability that the character is an error at each position.)  
- **a correction network**: similar to solely using BERT.

## Contributions

1. CSC 문제 해결을 위한 Soft-Masked BERT 구조 제안
  (proposal of the novel neural architecture Soft-Masked BERT for the CSC problem)  
2. Soft-Masked BERT의 효과에 대한 경험적 검증
  (empirical verification of the effectiveness of Soft-Masked BERT.)  

## Our Approach

### Problem and Motivation

CSC는 n개의 문자 혹은 단어 X가 주어졌을 때, 같은 길이의 Y로 변환하는 문제로 볼 수 있고, 아래와 같은 수식으로 표현할 수 있습니다.  

X = (x1, x2, ···, xn) => Y = (y1, y2, ···, yn)

sequential labeling problem을 X=>Y로의 함수라고 볼 때 쉬운 문제일 수 있지만, 아주 적은 수의 문자만 치환되고 대부분은 복사되어야 한다는 점에서 쉽지 않습니다.

CSC의 SOTA는 BERT를 활용하는데, 본 연구에서는 이 성능이 더 향상 될 수 있다고 합니다. 일반적인 BERT based 방법에서는 교정하지 않는 경향이 있습니다. pre-training BERT는 prediction을 위해 15%만 maksed 합니다. 이는 error detection에 충분하지 않습니다. 이 부분이 새로운 모델을 제안하게된 이유입니다.

### Model

![Fig1](https://github.com/hexists/review_paper/blob/master/imgs/SMBERT_Fig1.png)

- Detection Network: 에러 확률 예측
- soft masking: 예측 결과를 전달(Detection Network => Correction Network)
- Correction Network: 에러 교정 확률 예측

- Flow
  - embedding: input sentence => input embedding
  - Detection Network
    - input: sequence of embeddings
    - output: probabilities of error for sequence of characters (에러 확률)  
  - Soft Masking
    - weighted sum of the input embeddings  
    - [MASK] embeddings weighted by the error probabilities (에러 확률에 따른 [MASK] 임베딩)  
  - Correction Network
    - input: soft-masked embeddings
    - outputs: the probabilities of error corrections (에러 교정 확률)  
    - BERT model whose final layer consists of a softmax function for all characters. (모든 문자에 대한 softmax 함수로 final layer가 구성된 BERT 모델)
  - residual connection between the input embeddings and the embeddings at the final layer.   

### Detection Network

**sequential binary labeling model**
- input: the sequence of embeddings E = (e1, e2, ···, en), where ei denotes the embedding of character xi
  - ei: sum of the **word** embedding, **position** embedding, **segment** embedding of the character
- output: sequence of labels G = (g1,g2, ···, gn), where gi denotes the label of the i character
  - 1 means: incorrect
  - 0 means: correct
  - probability pi, likelihood of being 1
  - The higher pi is the more likely the character is incorrect. (오류 발생 확률)
- Bi-GRU network 사용

![Fig1](https://github.com/hexists/review_paper/blob/master/imgs/SMBERT_notation1.png)

Pd(gi = 1|X): conditional probability  
시그마: sigmoid function  
hdi: hidden state of Bi-GRU  
wd, bd: parameters  

![Fig2_4](https://github.com/hexists/review_paper/blob/master/imgs/SMBERT_notation2_4.png)

#### soft masking e′i  
![Fig5](https://github.com/hexists/review_paper/blob/master/imgs/SMBERT_notation5.png)

ei: input embedding  
emask: mask embedding
error is high, close to emask

### Correction Network

sequential multi-class labeling model based on BERT

input: sequence of soft-masked embeddings E′ = (e′1, e′2, ···, e′n)  
output: sequence of characters Y =(y1, y2, ···, yn)  

전체 sequence를 입력으로 하는 12층으로 구성된 BERT 사용  
(BERT consists of a stack of 12 identical blocks taking the entire sequence as input.)  

![Fig6_8](https://github.com/hexists/review_paper/blob/master/imgs/SMBERT_notation6_8.png)

Q, K, V: same matrices, input sequences or output of the previous block  
MultiHead: multi-head self-attention  
Attention: self-attention  
FNN: feed-forward network  
WO, WiQ, WiK, WiV , W1, W2, b1, b2: parameters  
the sequence of hidden states at the final layer of BERT: Hc = (hc1,hc2,··· ,hcn)  

sequence의 각 문자에 대한 에러 교정 확률  
![Fig9](https://github.com/hexists/review_paper/blob/master/imgs/SMBERT_notation9.png)

hi denotes the hidden state, W and b are parameters.  
hi에는 residual connection이 포함되어 있음(linear combination)  
![Fig10](https://github.com/hexists/review_paper/blob/master/imgs/SMBERT_notation10.png)

### Learning

pre-trained BERT + training(origin sequence to corrected sequence)  
{(X1,Y1),(X2,Y2),...,(XN,YN)}

#### 학습 데이터 생성 방법  
오류가 없는 Yi에 대해 반복적으로 오류가 포함된 sequence Xi 생성(confusion table 사용, i = 1, 2, ···, N)  

**objective function**  
![Fig11_12](https://github.com/hexists/review_paper/blob/master/imgs/SMBERT_notation11_12.png)

Ld: for training of the detection network
Lc: for training of the correction network

The two functions are linearly combined as the overall objective in learning.
![Fig13](https://github.com/hexists/review_paper/blob/master/imgs/SMBERT_notation13.png)


## Experimental Results

### Datasets

**SIGHAN dataset 사용**: small dataset, 1,100 texts and 461 types of errors (characters)  
추가로, News Title에서 추출한 데이터 생성, The dataset contains 15,730 texts. There are 5,423 texts containing er- rors, in 3,441 types.  

automatically generate a dataset, 500만 뉴스 타이틀 수집 후 동음에 대한 confusion matrix 생성,  
텍스트의 15%를 다른 문자로 교체해서 오류 생성(80%는 동음이 있는 문자, 20%는 임의의 문자)  
(중국어 오류의 80%는 homophonous characters의 오류이기 때문에)  

### Baselines

- NTOU: n-gram model and a rule-based classifier  
- NCTU-NTUT: word vec- tors and conditional random field   
- HanSpeller++: hidden Markov model to generate candidates and a filter to rerank candidates  
- Hybrid: BiLSTM-based model trained on a generated dataset  
- Confusionset: Seq2Seq model consisting of a pointer network and copy mechanism  
- FASPell: Seq2Seq model for CSC employing BERT as a denoising auto-encoder and a decoder BERT-Pretrain is the method of using a pre-trained BERT  
- BERT-Finetune: fine-tuned BERT  

### Experiment Setting

**detection과 correction의 accuracy를 평가**  
correction이 detection 보다 더 어려움  

참고, [실험에 사용한 pre-trained BERT model](https://github.com/huggingface/transformers)  
500만개의 학습 데이터를 이용해서 모델을 fine-tuning하고, SIGHAN 학습 데이터를 이용해서 다시 fine-tuning함  

### Main Results

![Table2](https://github.com/hexists/review_paper/blob/master/imgs/SMBERT_Table2.png)

- News Title에서 Soft-Masked BERT 좋은 성능  
- News Title에서 correction level의 recall 중 best results는 54% 향상됐는데, 이는 54%의 오류를 더 찾아낸다는 의미  
- 또한, correction level precision은 55% 향상됨  

- HanSpeller++은 highest precision on SIGHAN  
- 수작업으로 생성된 규칙과 feature들로 false detections 잘 제거하기 때문임  
- 이 방법은 많은 비용이 필요하고, 일반화하거나 다른 도메인에 적용하기 어려움  

- BERT-Pretrain의 성능이 좋지 않은데, fine-tuning없이 사용하는 BERT는 잘 동작하지 않음  
- 이 결과를 보면, error detection은 CSC에서 BERT 활용할 때 중요한 부분이고, soft masking은 실제로 효과적인 점을 알 수 있음  

### Effect of Hyper Parameter

![Table3](https://github.com/hexists/review_paper/blob/master/imgs/SMBERT_Table3.png)

- 학습데이터가 더 많다면, 더 높은 성능을 기대할 수 있음  
- Soft-Masked BERT는 BERT-Finetune 보다 성능이 모두 뛰어남  

![Table5](https://github.com/hexists/review_paper/blob/master/imgs/SMBERT_Table5.png)

- λ value가 큰 경우는 error correction에서 higher weight를 의미함  
- The highest F1 score은 λ=0.8인 경우임  

### Ablation Study

![Table4](https://github.com/hexists/review_paper/blob/master/imgs/SMBERT_Table4.png)

- Soft-Masked BERT에서 중요한 요소들을 확인 할 수 있음  
- Soft-Masked BERT-R: residual connection 제거  
- Hard-Masked BERT: detection network에서 전달된 에러 확률이 임계값을 초과(0.95, 0.9, 07)  
- Rand-Masked BERT: 에러 확률이 랜덤  
- BERT-Finetune + Force: upper bound, 오류가 있는 위치에서만 예측하도록 함  
- **여전히 성능향상 할 부분이 많음을 알 수 있음**  


### Discussions

- Soft-Masked BERT가 BERT-Finetune보다 global context information를 더 효과적으로 사용함을 알 수 있음  
- 성능에 영향을 미치는 2가지 오류 유형을 발견했음  
  - 강력한 추론 능력을 필요로 하는 오류(100개의 샘플 중 67%)
  - 세계 지식 부족으로 인한 오류(100개 샘플 중 11%)

## References
- [bytedance](https://ailab.bytedance.com/)  

## Codes
- [https://github.com/hiyoung123/SoftMaskedBert](https://github.com/hiyoung123/SoftMaskedBert), 공식 코드는 아님