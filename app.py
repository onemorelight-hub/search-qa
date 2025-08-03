import streamlit as st
from transformers import pipeline
from bs4 import BeautifulSoup
import requests
from urllib.parse import urlparse, parse_qs, unquote, quote
import urllib3
urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

# Load QA model
qa_pipeline = pipeline("question-answering", model="deepset/roberta-base-squad2")

st.title("Ask Anything")

query = st.text_input("Ask your question:")


def extract_real_url(duck_url):
    try:
        parsed = urlparse(duck_url)
        query = parse_qs(parsed.query)
        return unquote(query.get("uddg", [""])[0])
    except:
        return ""


def get_top_links(query, max_results=5):
    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        url = f"https://html.duckduckgo.com/html/?q={quote(query)}"
        response = requests.get(url, headers=headers, timeout=10, verify=False)
        soup = BeautifulSoup(response.text, 'html.parser')
        links = []

        for a in soup.select("a.result__a"):
            raw_link = a.get("href")
            clean_link = extract_real_url(raw_link)
            if clean_link and "http" in clean_link:
                links.append(clean_link)
                if len(links) >= max_results:
                    break
        return links
    except Exception as e:
        return []


def extract_text_from_url(url):
    try:
        headers = {"User-Agent": "Mozilla/5.0"}
        response = requests.get(url, headers=headers, timeout=10, verify=False)
        soup = BeautifulSoup(response.text, 'html.parser')

        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()

        paragraphs = soup.find_all('p')
        content = " ".join(p.get_text(strip=True) for p in paragraphs)
        return content[:8000]  # avoid overflow
    except Exception as e:
        return ""


def answer_from_links(query, links):
    best_answer = ""
    best_score = 0.0
    sources = []

    for url in links:
        context = extract_text_from_url(url)
        if not context:
            continue

        try:
            input_data = {'question': query, 'context': context}
            result = qa_pipeline(input_data)
            if result['score'] > best_score and result['answer'].strip():
                best_score = result['score']
                best_answer = result['answer']
            sources.append(url)
        except Exception as e:
            continue

    return best_answer if best_answer else "Sorry, couldn't find a reliable answer.", sources


if st.button("Search Answer") and query:
    with st.spinner("Searching and reading..."):
        links = get_top_links(query)
        answer, sources = answer_from_links(query, links)

    st.subheader("Answer")
    st.write(answer)

    if sources:
        st.subheader("Sources")
        for link in sources:
            st.markdown(f"- [{link}]({link})")
