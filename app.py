import streamlit as st
import google.generativeai as genai
from serpapi import GoogleSearch
from urllib.parse import urlparse, unquote
from collections import Counter
import re
import os

# 嘗試載入 jieba（可選）
try:
    import jieba
    JIEBA_AVAILABLE = True
except ImportError:
    JIEBA_AVAILABLE = False

# 最大評論數（你自己決定的 150 則）
MAX_REVIEWS = 150

# 從 Streamlit Cloud 的 Secrets Manager 取得 API Key（安全，不會曝光）
GEMINI_API_KEY = st.secrets["GEMINI_API_KEY"]
SERP_API_KEY = st.secrets["SERP_API_KEY"]

# 中文停用詞
CHINESE_STOPWORDS = set([
    "的", "了", "很", "又", "也", "都", "在", "就", "而且", "但是",
    "我們", "你們", "他們", "這家", "這間", "這個", "那個", "餐廳",
    "感覺", "真的", "非常", "還", "會", "說", "跟", "給",
    "如果", "因為", "所以", "然後", "呢", "嗎", "吧"
])

# -----------------------------------------------------
# Page UI
# -----------------------------------------------------
st.set_page_config(page_title="餐廳避雷針", page_icon="🍜")

st.title("🍜 Google Maps 評論分析神器（全部評論 + 食物避雷）")
st.markdown("輸入店名或貼上 Google Maps 連結，我將替你抓最新評論並產生專業食物避雷分析）")


# -----------------------------------------------------
# 工具函數
# -----------------------------------------------------

def extract_name_from_maps_url(url: str):
    try:
        parsed = urlparse(url)
        path = parsed.path
        if "/place/" in path:
            name = path.split("/place/")[1].split("/")[0]
            name = unquote(name)
            name = name.replace("+", " ").strip()
            if "@" not in name:
                return name
        return None
    except:
        return None


def tokenize(text: str):
    if not text:
        return []

    if JIEBA_AVAILABLE:
        raw_tokens = jieba.lcut(text)
        tokens = []
        for t in raw_tokens:
            t = t.strip()
            if len(t) < 2:
                continue
            if t in CHINESE_STOPWORDS:
                continue
            tokens.append(t.lower())
        return tokens

    tokens = re.findall(r"[\u4e00-\u9fff]{2,}|[a-zA-Z]{2,}", text)
    return [t.lower() for t in tokens if t not in CHINESE_STOPWORDS]


def extract_review_text(review):
    """取得評論文字（翻譯後優先）"""
    ex = review.get("extracted_snippet")
    if ex:
        return ex.get("translated") or ex.get("original") or ""
    return review.get("snippet", "")


# -----------------------------------------------------
# 1) 用 google_maps 找店 + data_id
# -----------------------------------------------------
def search_place(search_text, api_key):
    params = {
        "engine": "google_maps",
        "type": "search",
        "q": search_text,
        "hl": "zh-TW",
        "api_key": api_key,
    }
    res = GoogleSearch(params).get_dict()

    if "error" in res:
        return None, None, f"SerpApi 錯誤：{res['error']}"

    place = None
    if "place_results" in res:
        place = res["place_results"]
    elif res.get("local_results"):
        place = res["local_results"][0]

    if not place:
        return None, None, "找不到對應店家，請確認名稱是否正確。"

    return place.get("title"), place.get("data_id"), None


# -----------------------------------------------------
# 2) 用 google_maps_reviews 抓全部評論（自動翻頁）
# -----------------------------------------------------
def fetch_all_reviews(data_id, api_key, max_reviews=MAX_REVIEWS):
    all_reviews = []
    next_token = None

    while True:
        params = {
            "engine": "google_maps_reviews",
            "data_id": data_id,
            "hl": "zh-TW",
            "api_key": api_key
        }
        if next_token:
            params["next_page_token"] = next_token

        res = GoogleSearch(params).get_dict()

        if "error" in res:
            return all_reviews, f"SerpApi 錯誤：{res['error']}"

        reviews = res.get("reviews", [])
        if not reviews:
            break

        all_reviews.extend(reviews)
        if len(all_reviews) >= max_reviews:
            break

        next_token = res.get("serpapi_pagination", {}).get("next_page_token")
        if not next_token:
            break

    return all_reviews[:max_reviews], None


# -----------------------------------------------------
# 3) 拆正負評 + 關鍵字統計（後端使用，不顯示）
# -----------------------------------------------------
def split_reviews(reviews):
    pos, neg = [], []
    for r in reviews:
        try:
            rating = float(r.get("rating", 0))
        except:
            continue
        if rating >= 4:
            pos.append(r)
        elif rating <= 2:
            neg.append(r)
    return pos, neg


def keyword_count(reviews):
    counter = Counter()
    for r in reviews:
        text = extract_review_text(r)
        for t in tokenize(text):
            counter[t] += 1
    return counter


# -----------------------------------------------------
# 4) Gemini AI 分析
# -----------------------------------------------------
def build_ai_review_snippet(reviews, limit=8000):
    text = ""
    for r in reviews:
        t = extract_review_text(r)
        line = f"[{r.get('rating')}★] {t}\n"
        if len(text) + len(line) > limit:
            break
        text += line
    return text


def analyze_with_gemini(place_name, reviews, pos_kw, neg_kw, api_key):
    genai.configure(api_key=api_key)
    model = genai.GenerativeModel("gemini-2.5-flash")

    snippet = build_ai_review_snippet(reviews)

    pos_text = ", ".join([f"{w}（{c}次）" for w, c in pos_kw[:15]]) or "無"
    neg_text = ", ".join([f"{w}（{c}次）" for w, c in neg_kw[:15]]) or "無"

    prompt = f"""
你是一位專業的美食評論分析師，擅長從 Google Maps 中抽取真實洞察並偵測洗評價。

餐廳名稱：{place_name}

以下為部分評論（節錄）：
{snippet}

關鍵字（僅供你分析，不需逐字引用）：
- 好評關鍵字：{pos_text}
- 負評關鍵字：{neg_text}

請依照以下格式輸出（務必分段）：

## 🕵️‍♂️ 洗評價偵測  
判斷是否有「五星送小菜」「打卡送肉」「洗評論」等異常現象。

## 👍 推薦必點  
根據評論整理 3–5 項最常被稱讚的菜色或特色。

## 🚫 避雷指南（食物相關）  
請直接列出：  
- 評論中最常被抱怨的料理名稱（例如：牛肉麵、炸雞、海鮮炒飯等）  
- 每道料理的典型負評（太鹹、太油、份量少、不新鮮等）  
⚠ 請務必「點名菜色」，不要只描述抽象問題。

## 🚫 避雷指南（非食物）  
列出與料理無關但被頻繁抱怨的項目：  
- 服務（態度差、收銀不友善）  
- 環境（髒亂、噪音大）  
- 價格（貴、份量不符）  
- 等候（上菜慢、排太久）  

## 💡 總結建議  
一句話告訴我這家店是否值得去、適合怎樣的客群。
"""

    res = model.generate_content(prompt)
    return res.text


# -----------------------------------------------------
# Streamlit 主程序
# -----------------------------------------------------

user_input = st.text_input("請輸入餐廳名稱或貼上 Google Maps 連結：")

if st.button("開始分析 🚀"):

    if not SERP_API_KEY or not GEMINI_API_KEY:
        st.error("後端未正確設定 API Key（請在 Streamlit Cloud 的 Secrets 設定）")
        st.stop()

    search_text = user_input.strip()

    # 若是網址 → 嘗試抽店名
    if "http" in search_text:
        with st.spinner("正在解析網址…"):
            name_from_url = extract_name_from_maps_url(search_text)
            if name_from_url:
                search_text = name_from_url

    # Step 1：搜尋店家
    with st.spinner(f"正在搜尋 {search_text}…"):
        place_name, data_id, err = search_place(search_text, SERP_API_KEY)
        if err:
            st.error(err)
            st.stop()
        st.success(f"找到：{place_name}")

    # Step 2：抓全部評論
    with st.spinner(f"正在抓取最新 {MAX_REVIEWS} 則評論…"):
        reviews, err = fetch_all_reviews(data_id, SERP_API_KEY)
        if err:
            st.error(err)
            st.stop()

    if not reviews:
        st.warning("這家店沒有可用評論。")
        st.stop()

    st.info(f"已抓取 {len(reviews)} 則評論，AI 正在分析中…")

    # Step 3：後端關鍵字統計（不顯示）
    pos_reviews, neg_reviews = split_reviews(reviews)
    pos_kw = keyword_count(pos_reviews)
    neg_kw = keyword_count(neg_reviews)

    # Step 4：AI 分析
    with st.spinner("AI 正在生成完整分析報告…"):
        ai_report = analyze_with_gemini(place_name, reviews, pos_kw.most_common(30), neg_kw.most_common(30), GEMINI_API_KEY)

    st.markdown("---")
    st.subheader("🤖 AI 分析結果")
    st.markdown(ai_report)
