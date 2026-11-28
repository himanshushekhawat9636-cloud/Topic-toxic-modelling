# TopicLens – Text Topic Modelling

TopicLens is an NLP application that automatically discovers hidden topics in a collection of text documents and assigns each document to its most relevant topic. It is built with Python, scikit-learn, gensim and Streamlit.

## Problem Statement
Organisations collect huge amounts of text (feedback, news, emails, tickets). Reading it manually is not practical. TopicLens uses unsupervised learning to find the common themes without needing labelled data.

## Features
- Upload multiple `.txt` files or a `.csv` dataset, or use the built-in 20 Newsgroups sample
- Run Topic Modelling button with adjustable number of topics and words per topic
- EDA tab: document length distribution, top words, word cloud, raw vs cleaned text
- Topics tab: top words of each topic with bar chart and word cloud
- Distribution tab: number of documents per topic
- Documents tab: topic and confidence for every document, with CSV download
- Evaluation tab: coherence (C_v), perplexity, best number of topics, LDA vs NMF comparison

## Dataset
20 Newsgroups (loaded through scikit-learn, headers, footers and quotes removed). Labels are not used for training because topic modelling is unsupervised.

## Methodology
1. **Data cleaning:** remove empty and very short documents
2. **Text preprocessing:** lowercasing, URL and email removal, punctuation and number removal, stopword removal, lemmatization (Porter stemming as fallback)
3. **Feature engineering:** Bag of Words for LDA, TF-IDF for NMF
4. **Models:** Latent Dirichlet Allocation (LDA) and Non-negative Matrix Factorization (NMF)
5. **Evaluation:** coherence score (C_v), perplexity, coherence across different numbers of topics
6. **GUI:** Streamlit dashboard

## Project Structure
```
TEXT TOPIC-MODELLING-PROJECT/
├── app.py              # Streamlit dashboard
├── utils.py            # Text preprocessing
├── requirements.txt
├── README.md
├── data/               # sample files
├── models/
└── screenshots/
```

## Setup
```bash
git clone <your-repo-link>
cd <repo-folder>
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
python -m pip install -r requirements.txt
```

## Run
```bash
python -m streamlit run app.py
```
Open `http://localhost:8501` in the browser.

## How to Use
1. Choose **Use sample dataset** or **Upload my files**
2. Set the number of topics and words per topic
3. Click **Run Topic Modelling**
4. Explore the EDA, Topics, Distribution, Documents and Evaluation tabs

## Screenshots
| | |
|---|---|
| ![Home](screenshots/01_home.png) | ![EDA](screenshots/04_eda.png) |
| ![Topics](screenshots/06_topics.png) | ![Documents](screenshots/08_documents.png) |
| ![Evaluation](screenshots/09_evaluation.png) | |

## Real-World Applications
Customer feedback analysis, news grouping, research paper clustering, support ticket categorisation.

## Limitations
- The number of topics must be chosen by the user
- LDA works best with reasonably long documents
- Topic names are not generated automatically and need human interpretation
- Only English text is supported

## Future Scope
- Automatic topic labelling
- BERTopic and embedding-based models
- Multilingual support
- Dynamic topic tracking over time
## Screenshots

### Home
![Home](screenshots/01_home.png)

### Upload Dataset
![Upload Dataset](screenshots/upload_dataset.png)

### Sample Dataset
![Sample Dataset](screenshots/sample_dataset.png)

### Documents
![Documents](screenshots/Documents.png)

### Distribution
![Distribution](screenshots/Distribution.png)

### Evaluation
![Evaluation](screenshots/Evaluation.png)

### LDA vs NMF
![LDA vs NMF](screenshots/LDA_VS_NMF.png)

