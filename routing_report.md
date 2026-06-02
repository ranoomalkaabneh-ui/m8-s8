# Routing Report — Module 8 Tuesday Stretch

> 300–500 words. Replace the placeholder text in each section with your analysis.

## 1. Per-Query-Type Classifier Accuracy

In this project, I used a simple rule-based classifier to split queries into three types: factoid, semantic, and mixed. The classification is based on keywords and patterns. For example, factoid queries are detected when the query includes numbers or WH-questions like “what is” or “when did”. Semantic queries are identified using words like “explain”, “compare”, “difference between”, and “why”. If a query does not clearly match either category, it is labeled as mixed and sent to the hybrid retriever.

Overall, the classifier works well for clear factoid questions because they are easy to detect. However, it sometimes makes mistakes when the query is more ambiguous. For example, the query “Find posts about ‘machine learning’” was incorrectly classified as factoid, even though it is more semantic or mixed in nature. This shows that simple rule-based systems are limited when understanding real query intent.



## 2. Routed Retriever Metrics

| Retriever    | recall@5 | recall@10 |   MRR |
| ------------ | -------: | --------: | ----: |
| BM25         |    0.600 |     0.700 | 0.574 |
| Dense        |    0.900 |     0.933 | 0.670 |
| Hybrid α=0.5 |    0.883 |     1.000 | 0.671 |
| Routed       |    0.867 |     0.917 | 0.685 |

From the results, BM25 performs the worst overall, especially on paraphrastic queries, but it still works well for factoid questions. Dense retrieval performs very strongly on semantic queries and achieves the highest recall@5. Hybrid retrieval gives the best overall coverage, reaching perfect recall@10, meaning it retrieves all relevant documents within the top results.

The routed system achieves the highest MRR score (0.685), which means it ranks relevant documents higher on average, even though it is not always the best in recall.



## 3. When Does Routing Win, When Does It Lose, Why

Routing works best when the classifier correctly identifies the query type. For example, factoid questions like “What happened in 2020?” are routed to BM25 and perform well. Semantic questions like “How do vector databases help semantic search?” are routed to Dense and also perform strongly.

However, routing performs worse when the classifier makes mistakes. For instance, the query “Find posts about ‘machine learning’” was incorrectly classified as factoid, which leads to a less optimal retrieval choice. In such cases, Dense or Hybrid would have worked better.

To improve the system, the classifier could be upgraded to an embedding-based model instead of simple rules. Another improvement would be to add a confidence score so that when the classifier is unsure, the system falls back to hybrid retrieval automatically.

