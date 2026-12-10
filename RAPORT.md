## 1\. Întrebarea

4. Recomandări din note vs. din descrieri (embeddings)? · precizie

## 2\. Rezultatele

C1– Matrix Factorization
Precision@5 = 29,55%; RMSE = 0,72; R² = 0,55

C2-Content-Based Filtering (EmbeddingGemma, Cosine Similarity)
Precision@5 = 15,88%

C3– Hybrid Recommender (50% C1 + 50% C2, Min-Max Normalization)
Precision@5 = 26,09%

## 3\. Concluzia și implementarea

Configurația aleasă: C1-Matrix Factorization.
A obținut cea mai mare precizie dintre cele trei configurații testate. Metoda hibridă a îmbunătățit precizia C2 cu 10,21 puncte procentuale, dar tot nu a depășit C1. 

pagina Recomandări (/Recommendations).
RecommenderTrainer.cs 
RecommendationsController.cs
Views/Recommendations/Index.cshtml
MLModels/BookRecommender.zip

## 4\. Folosirea AI

* Instrumente folosite: ChatGPT
* La ce pași: înțelegerea aprofundată a algoritmilor de recomandare, generarea codului, depanarea codului.