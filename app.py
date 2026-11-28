import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from collections import Counter
from wordcloud import WordCloud
from sklearn.datasets import fetch_20newsgroups
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.decomposition import LatentDirichletAllocation, NMF
from gensim.corpora import Dictionary
from gensim.models import CoherenceModel
from utils import clean_text

st.set_page_config(page_title="TopicLens", layout="wide")
st.title("TopicLens – Text Topic Modelling")


@st.cache_data(show_spinner=False)
def load_sample():
    data = fetch_20newsgroups(subset='all', remove=('headers', 'footers', 'quotes'))
    return [d for d in data.data if len(d.strip()) > 50]


def top_words(model, words, n):
    return [[words[j] for j in comp.argsort()[-n:][::-1]] for comp in model.components_]


def coherence(topics, tokens, dictionary):
    cm = CoherenceModel(topics=topics, texts=tokens, dictionary=dictionary,
                        coherence='c_v', processes=1)
    return cm.get_coherence()


# ---------------- Sidebar ----------------
st.sidebar.header("Settings")
source = st.sidebar.radio("Data source", ["Use sample dataset (20 Newsgroups)", "Upload my files"])
files, n_docs = None, 500
if source == "Upload my files":
    files = st.sidebar.file_uploader("Upload .txt files or CSV", type=['txt', 'csv'],
                                     accept_multiple_files=True)
else:
    n_docs = st.sidebar.slider("Number of sample documents", 100, 2000, 500, step=100)

n_topics = st.sidebar.slider("Number of topics", 2, 15, 5)
n_words = st.sidebar.slider("Words per topic", 5, 20, 10)
run = st.sidebar.button("Run Topic Modelling")

# ---------------- Run: results are saved in session_state ----------------
if run:
    docs = []
    if source == "Upload my files":
        if not files:
            st.warning("Please upload files first or choose the sample dataset.")
            st.stop()
        for f in files:
            if f.name.endswith('.csv'):
                docs += pd.read_csv(f).iloc[:, 0].astype(str).tolist()
            else:
                docs.append(f.read().decode('utf-8', errors='ignore'))
    else:
        with st.spinner("Loading dataset..."):
            docs = load_sample()[:n_docs]

    if len(docs) < n_topics:
        st.error("Not enough documents. Reduce the number of topics.")
        st.stop()

    with st.spinner("Training models..."):
        tokens = [clean_text(d) for d in docs]
        cleaned = [' '.join(t) for t in tokens]

        # LDA uses Bag of Words
        bow = CountVectorizer(max_df=0.95, min_df=2, max_features=3000)
        X_bow = bow.fit_transform(cleaned)
        lda = LatentDirichletAllocation(n_components=n_topics, random_state=42,
                                        max_iter=20).fit(X_bow)

        # NMF uses TF-IDF
        tfidf = TfidfVectorizer(max_df=0.95, min_df=2, max_features=3000)
        X_tfidf = tfidf.fit_transform(cleaned)
        nmf = NMF(n_components=n_topics, random_state=42, init='nndsvd').fit(X_tfidf)

        dt = lda.transform(X_bow)

    st.session_state['res'] = dict(
        docs=docs, tokens=tokens, cleaned=cleaned,
        bow=bow, X_bow=X_bow, lda=lda, nmf=nmf, tfidf=tfidf,
        words=bow.get_feature_names_out(), nmf_words=tfidf.get_feature_names_out(),
        dt=dt, n_topics=n_topics, n_words=n_words,
        perplexity=lda.perplexity(X_bow))
    st.session_state.pop('eval', None)

# ---------------- Display ----------------
if 'res' not in st.session_state:
    st.info("Choose a data source in the sidebar and click **Run Topic Modelling**.")
    st.stop()

R = st.session_state['res']
docs, tokens, lda, words = R['docs'], R['tokens'], R['lda'], R['words']
dt = R['dt']
K = R['n_topics']

result = pd.DataFrame({
    'Document': [d[:100].replace('\n', ' ') + '...' for d in docs],
    'Topic': dt.argmax(axis=1),
    'Confidence': dt.max(axis=1).round(3)})

c1, c2, c3, c4 = st.columns(4)
c1.metric("Documents", len(docs))
c2.metric("Topics", K)
c3.metric("Vocabulary", len(words))
c4.metric("Perplexity (LDA)", round(R['perplexity'], 1))

tab_eda, tab_topics, tab_dist, tab_docs, tab_eval = st.tabs(
    ["EDA", "Topics", "Distribution", "Documents", "Evaluation"])

# ---------- EDA ----------
with tab_eda:
    lengths = pd.Series([len(d.split()) for d in docs])
    clean_len = pd.Series([len(t) for t in tokens])
    e1, e2, e3 = st.columns(3)
    e1.metric("Avg words / doc (raw)", int(lengths.mean()))
    e2.metric("Avg words / doc (cleaned)", int(clean_len.mean()))
    e3.metric("Unique words (cleaned)", len(set(w for t in tokens for w in t)))

    col1, col2 = st.columns(2)
    with col1:
        st.subheader("Document length distribution")
        fig, ax = plt.subplots()
        ax.hist(lengths.clip(upper=lengths.quantile(0.99)), bins=30)
        ax.set_xlabel("Words per document")
        ax.set_ylabel("Number of documents")
        st.pyplot(fig)
    with col2:
        st.subheader("Top 20 most frequent words")
        common = Counter(w for t in tokens for w in t).most_common(20)
        fig, ax = plt.subplots()
        ax.barh([w for w, _ in common][::-1], [c for _, c in common][::-1])
        st.pyplot(fig)

    st.subheader("Word cloud (all documents)")
    wc = WordCloud(background_color='white', width=1000, height=400,
                   max_words=100).generate(' '.join(' '.join(t) for t in tokens))
    fig, ax = plt.subplots(figsize=(10, 4))
    ax.imshow(wc)
    ax.axis('off')
    st.pyplot(fig)

    st.subheader("Raw vs cleaned text (sample)")
    i = st.slider("Document number", 0, len(docs) - 1, 0)
    st.text_area("Raw", docs[i][:600], height=120)
    st.text_area("After preprocessing", R['cleaned'][i][:600], height=120)

# ---------- Topics ----------
with tab_topics:
    for i, comp in enumerate(lda.components_):
        idx = comp.argsort()[-R['n_words']:][::-1]
        with st.expander(f"Topic {i}: " + ', '.join(words[j] for j in idx[:5]),
                         expanded=(i == 0)):
            col1, col2 = st.columns(2)
            fig, ax = plt.subplots()
            ax.barh([words[j] for j in idx][::-1], [comp[j] for j in idx][::-1])
            col1.pyplot(fig)
            wc = WordCloud(background_color='white', width=500, height=350
                           ).generate_from_frequencies({words[j]: comp[j] for j in idx})
            fig2, ax2 = plt.subplots()
            ax2.imshow(wc)
            ax2.axis('off')
            col2.pyplot(fig2)

# ---------- Distribution ----------
with tab_dist:
    st.bar_chart(result['Topic'].value_counts().sort_index())

# ---------- Documents ----------
with tab_docs:
    st.dataframe(result, width='stretch')
    st.download_button("Download CSV", result.to_csv(index=False), "topics.csv")

# ---------- Evaluation ----------
with tab_eval:
    st.markdown("Topic modelling is **unsupervised**, so Accuracy/F1 do not apply. "
                "We evaluate with **Coherence (C_v)** and **Perplexity**. "
                "Higher coherence means more meaningful topics.")
    if st.button("Run Evaluation (may take a while)"):
        with st.spinner("Computing coherence scores..."):
            dictionary = Dictionary(tokens)
            lda_topics = top_words(lda, words, 10)
            nmf_topics = top_words(R['nmf'], R['nmf_words'], 10)
            lda_c = coherence(lda_topics, tokens, dictionary)
            nmf_c = coherence(nmf_topics, tokens, dictionary)

            sweep = []
            for k in [3, 5, 8, 10]:
                if k > len(docs):
                    continue
                m = LatentDirichletAllocation(n_components=k, random_state=42,
                                              max_iter=10).fit(R['X_bow'])
                sweep.append((k, coherence(top_words(m, words, 10), tokens, dictionary)))
        st.session_state['eval'] = dict(lda_c=lda_c, nmf_c=nmf_c, sweep=sweep,
                                        lda_topics=lda_topics, nmf_topics=nmf_topics)

    if 'eval' in st.session_state:
        E = st.session_state['eval']
        m1, m2, m3 = st.columns(3)
        m1.metric("LDA coherence", round(E['lda_c'], 3))
        m2.metric("NMF coherence", round(E['nmf_c'], 3))
        m3.metric("LDA perplexity", round(R['perplexity'], 1))

        st.subheader("Best number of topics")
        sw = pd.DataFrame(E['sweep'], columns=['Topics (k)', 'Coherence']).set_index('Topics (k)')
        st.line_chart(sw)
        best = sw['Coherence'].idxmax()
        st.success(f"Highest coherence was found at k = {best}.")

        st.subheader("LDA vs NMF: top words")
        comp_df = pd.DataFrame({
            'Topic': range(K),
            'LDA': [', '.join(t[:8]) for t in E['lda_topics']],
            'NMF': [', '.join(t[:8]) for t in E['nmf_topics']]})
        st.dataframe(comp_df, width='stretch', hide_index=True)