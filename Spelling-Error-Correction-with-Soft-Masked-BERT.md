[Spelling Error Correction with Soft-Masked BERT](https://www.aclweb.org/anthology/2020.acl-main.82.pdf)
-----

일단, 버트는 mask로 인해 error detection에 좋지 않다고 함
그래서, soft-masking 기술을 제안한다고 함

Chinese spelling error correction (CSC) at character-level << 이걸 고려한다고 하고

There are at least two challenges here, 두개의 도전 과제가 있는데 + table1 참고

>> table1 들어갈 자리


1) world knowledge is needed for spelling error correction.
金子塔: golden tower, 金字塔: pyramid

사람은 이런 경우에 world knowledge를 통해 교정할 수 있다.

2) sometimes inference is also required.
In fact, 胜 and the surrounding characters form a new valid word 求胜欲 (desire to win), rather than the intended word 求生欲 (desire to survive).

求生欲 원래 의도했던 단어지만, 求胜欲 이것도 새로운 단어라고 함
즉, 추론이 필요하다는?

Zhang et al. (2015)
- unified frame- work for CSC: error detection, candidate generation, and final candidate selection using traditional machine learning.

Wang et al. (2019)
- Seq2Seq model with copy mechanism which transforms an input sentence into a new sentence with spelling errors corrected.

Hong et al. (2019)
- a character-level BERT
- w/ spelling errors are generated using a large confusion table.
- We hypothesize that this might be due to the way of pre-training BERT with mask language modeling in which only about 15% of the characters in the text are masked, and thus it only learns the distribution of masked tokens and tends to choose not to make any correction. 
>> 15% masked로 correction을 잘 못 고를 수 있다는 점, BERT의 한계?

Soft-Masked BERT
- a detection network: similar to solely using BERT.
- a correction net- work based on BERT.: Bi-GRU network 
- The soft-masked embedding at each position is then inputted into the correction network. The correction network conducts error correction using BERT. 

The contributions of this work
(1) proposal of the novel neural architecture Soft-Masked BERT for the CSC problem
(2) empirical verifica- tion of the effectiveness of Soft-Masked BERT.


Soft-Masked BERT
a detection network based on Bi-GRU and a correction network based on BERT.





### references
- [bytedance](https://ailab.bytedance.com/)
