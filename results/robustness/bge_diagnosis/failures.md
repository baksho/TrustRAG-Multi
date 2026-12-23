# Questions where bge-reranker-base is worse than ms-marco (first 8)

## What datasets is the model evaluated on?

- gold (BM25 position 5, bge rank 8, bge score 0.016): "In this section we evaluate our model on the CNN, Daily Mail and CBT datasets. We show that despite the model's simplicity its ensembles achieve state-of-the-art performance on each of these datasets."
- bge first choice (section None, BM25 position 3, bge score 0.956): 'Table 4: Results of our AS Reader on the CNN and Daily Mail datasets. Results for models marked with † are taken from (Hermann et al., 2015), results of models marked with ‡ are taken from (Hill et al., 2015). Performance of ‡models was evaluated only on CNN dataset.'

## what results do they achieve?

- gold (BM25 position 2, bge rank 1, bge score 0.033): "By analyzing the confusing matrices (Figure FIGREF19 ) of predicted results, we can find that the accuracy is high in several dialects' recognition, such as Shanghai (98.8%) and Hefei (99.8%), but the systems have some trouble while recognizing Minnan and Kekka, Hebei and Shanxi. The results accord "
- bge first choice (section 'Comparison of different RNN structures', BM25 position 0, bge score 0.049): 'We evaluate the three-stage system with the same experiments, and the results (Table TABREF23 ) demonstrate that the three-stage system can achieve high accuracy in long duration task by larger BLSTM layers and the BGRU structure outperforms BLSTM on the whole. But adding the third RNN layer also do'

## Is the distribution of the edits uniform across all languages?

- gold (BM25 position 2, bge rank 7, bge score 0.014): 'See Figure FIGREF33 for an overview of the distributions of these computed statistics per category for English. We observed similar trends for other two languages (Chinese and Japanese), except for a slightly larger number of spell edits, mainly due to the non-Latin character conversion errors. We a'
- bge first choice (section 'Introduction', BM25 position 12, bge score 0.732): 'As one way to complement this lack of resources, Wikipedia has been utilized as a rich source of textual edits, including typos BIBREF7, BIBREF8, BIBREF9. However, the edits harvested from Wikipedia are often very noisy and diverse in their types, containing edits from typos to adding and modifying '

## What were the usual logical approaches of the time period?

- gold (BM25 position 1, bge rank 20, bge score 0.000): 'One of the first recorded attempts of producing a machine translation system in the USSR was in 1954 BIBREF6, and the attempt was applauded by the Communist party of the Soviet Union, by the USSR Committee for Science and Technology and the USSR Academy of Sciences. The source does not specify how t'
- bge first choice (section 'Contributions of the Croatian group', BM25 position 26, bge score 0.001): 'Finka and Laszlo envisioned three main data preparation tasks that are needed before prototype development could commence BIBREF10. The first task is to compile a dictionary of words sorted from the end of the word to the beginning. This would enable the development of what is now called stemming an'

## What blackmarket services do they look at?

- gold (BM25 position 9, bge rank 13, bge score 0.003): 'We collected data from Credit-based Freemium services because their service model is easy to understand. We crawled two blackmarket sites – YouLikeHits and Like4Like, between the period of February and April 2019. We created dummy accounts (after careful IRB approval) on these sites to participate i'
- bge first choice (section 'Introduction', BM25 position 13, bge score 0.909): 'Twitter is an important medium for people and companies to promote their products, ideologies, or to reach out and connect with other people in the form of micro-conversations. Twitter provides users with multiple ways of showing their support towards a tweet in the form of Likes, Retweets and Quote'

## Is the performance improvement (with and without affect attributes) statistically significant?

- gold (BM25 position 1, bge rank 7, bge score 0.000): "Negative Emotion Sentences. The multivariate result was significant for negative emotion generated sentences (Pillai's Trace $=$ .130, F(4,413) $=$ 2.30, p $<$ .0005). Follow up ANOVAs revealed significant results for affective valence and happy DVs with p $<$ .0005, indicating that the affective va"
- bge first choice (section 'Introduction', BM25 position 0, bge score 0.002): 'Q3:Does the automatic inference of affect category from the context words improve language modeling performance of the proposed Affect-LM over the baseline as measured by perplexity?'

## what was the previous best results model?

- gold (BM25 position 3, bge rank 8, bge score 0.001): 'The results, including each of the training scenarios noted earlier, are presented in Table TABREF18 . Precision, recall, and F1 on the positive (sarcastic) class were recorded. The highest F1 achieved (0.780) among all cases was from training on the EasyAdapted Twitter and Amazon data. In compariso'
- bge first choice (section 'Conclusions', BM25 position 29, bge score 0.419): 'This work develops a set of domain-independent features and demonstrates their usefulness for general sarcasm detection. Moreover, it shows that by applying a domain adaptation step to the extracted features, even a surplus of “bad” training data can be used to improve the performance of the classif'

## Which measures of inter-annotator agreement are used?

- gold (BM25 position 13, bge rank 10, bge score 0.230): 'In general, the agreement can be estimated between any two methods of generating data. One of the main ideas of this work is to use the same measures to estimate the agreement between the human annotators as well as the agreement between the results of automated classification and the “gold standard'
- bge first choice (section None, BM25 position 0, bge score 0.849): 'Table 4. The self- and inter-annotator agreement measures. The 95% confidence intervals for Alpha are computed by bootstrapping. Albanian and Spanish (in bold) have very low agreement values.'
