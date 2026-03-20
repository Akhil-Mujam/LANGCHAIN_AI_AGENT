import streamlit as st
import os
from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain.agents import create_agent
from langchain_core.tools import tool    
from langchain_community.tools.ddg_search import DuckDuckGoSearchRun
from langchain_core.messages import AIMessage, HumanMessage
from datetime import datetime
import requests

# ===================== LOAD ENVIRONMENT =====================
load_dotenv()
groq_api_key = os.getenv("apiKey")
news_api_key = os.getenv("NEWSAPI_API_KEY")

# ===================== LLM =====================
llm = ChatGroq(
    model="llama-3.3-70b-versatile",
    api_key=groq_api_key,
    temperature=0.1,
    max_retries=2
)

# ===================== TOOLS (using @tool decorator) =====================
# IMPORTANT: Use @tool decorator instead of Tool() wrapper.
# create_agent uses langgraph's ToolNode which calls get_type_hints() on
# the raw function — the @tool decorator handles this safely.

@tool
def get_current_time(query: str) -> str:
    """Get the current date and time in IST. Input is ignored."""
    return datetime.now().strftime("%Y-%m-%d %H:%M:%S IST")

@tool
def calculator(expression: str) -> str:
    """Evaluate a mathematical expression. Input must be a valid Python math expression e.g. '2+2' or '10*5/2'."""
    try:
        result = eval(expression)  # noqa: S307
        return str(result)
    except Exception as e:
        return f"Error calculating: {str(e)}"

@tool
def get_latest_news(query: str) -> str:
    """Get the latest news headlines. Input can be a topic, keyword, or category like 'sports', 'technology', 'business', 'health'."""
    if not news_api_key:
        return " News API key not found. Please add NEWSAPI_API_KEY to your .env file."

    url = "https://newsdata.io/api/1/latest"
    params = {"apikey": news_api_key, "language": "en"}

    categories = ["business", "entertainment", "health", "science", "sports", "technology", "top", "world"]
    detected_category = next((c for c in categories if c in query.lower()), None)

    if query:
        params["q"] = query
    if detected_category:
        params["category"] = detected_category
    elif not query:
        params["category"] = "top"

    try:
        response = requests.get(url, params=params, timeout=10)
        print(f'from latest_news response = {response}')
        response.raise_for_status()
        news_data = response.json()

        if news_data.get("status") != "success" or news_data.get("totalResults", 0) == 0:
            return get_location_news.invoke(query or "latest news")

        result = f" Latest News on **{query}**:\n\n" if query else "📰 Latest News:\n\n"
        for i, article in enumerate(news_data.get("results", [])[:5], 1):
            result += f"{i}. **{article.get('title', 'No title')}**\n"
            result += f"   Source: {article.get('source_name', 'Unknown')}\n"
            result += f"   Published: {article.get('pubDate', 'Unknown')}\n"
            result += f"   Summary: {article.get('description', 'No description available')}\n"
            result += f"   URL: {article.get('link', 'No URL available')}\n\n"
        return result

    except requests.exceptions.RequestException as e:
        return f" Error fetching news: {str(e)}"
    except Exception as e:
        return f"Unexpected error: {str(e)}"

@tool
def get_location_news(location: str) -> str:
    """Get the latest news for a specific city or location e.g. 'Chennai', 'Mumbai', 'New York'."""
    if not news_api_key:
        return " News API key not found. Please add NEWSAPI_API_KEY to your .env file."

    url = "https://newsdata.io/api/1/latest"
    params = {"apikey": news_api_key, "q": location, "language": "en"}

    try:
        response = requests.get(url, params=params, timeout=10)
        response.raise_for_status()
        news_data = response.json()

        if news_data.get("totalResults", 0) == 0:
            return f"No news found for **{location}**. Try a different location or broader term."

        result = f"📰 Latest News related to **{location}**:\n\n"
        for i, article in enumerate(news_data.get("results", [])[:5], 1):
            result += f"{i}. **{article.get('title', 'No title')}**\n"
            result += f"   Source: {article.get('source_name', 'Unknown')}\n"
            result += f"   Published: {article.get('pubDate', 'Unknown')}\n"
            result += f"   Summary: {article.get('description', 'No description available')}\n"
            result += f"   URL: {article.get('link', 'No URL available')}\n\n"
        return result

    except Exception as e:
        return f" Error fetching location news: {str(e)}"

@tool
def web_search(query: str) -> str:
    """Search the web for any current information, facts, or general knowledge."""
    search = DuckDuckGoSearchRun()
    return search.run(query)

# ===================== TOOL LIST =====================
tools = [
    web_search,
    calculator,
    get_current_time,
    get_latest_news,
    get_location_news,
]

# ===================== SYSTEM PROMPT =====================
SYSTEM_PROMPT = """You are a helpful, accurate AI assistant with real-time tools.

- Use get_latest_news for general or category-based news (sports, tech, business etc.)
- Use get_location_news when the user asks about news in a specific city or place.
- Use web_search for any other web lookups, current events, or general questions.
- Use calculator for any math expressions.
- Use get_current_time when the user asks about the current date or time.

Always think step-by-step and give clear, concise answers."""

# ===================== CREATE AGENT =====================
agent = create_agent(
    model=llm,
    tools=tools,
    system_prompt=SYSTEM_PROMPT,         # ✅ correct parameter name is `prompt`, not `system_prompt`
)

# ===================== STREAMLIT UI =====================
st.set_page_config(
    page_title="AI Agent Dashboard",
    page_icon="🤖",
    layout="centered",
    initial_sidebar_state="expanded"
)

st.title(" AI Agent Dashboard")
st.markdown(
    "Ask me anything! I can search the web, fetch latest news, do calculations, "
    "tell time, and more. Powered by **Groq + Llama 3.3**."
)

if "messages" not in st.session_state:
    st.session_state.messages = []

# Display existing chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Welcome message on first load
if len(st.session_state.messages) == 0:
    welcome = (
        " Hi! I'm your AI agent. How can I help today? "
        "Try asking for **latest news in Chennai**, a calculation, or anything else!"
    )
    st.session_state.messages.append({"role": "assistant", "content": welcome})
    with st.chat_message("assistant"):
        st.markdown(welcome)

# Chat input
if user_input := st.chat_input("Type your message here..."):
    st.session_state.messages.append({"role": "user", "content": user_input})
    with st.chat_message("user"):
        st.markdown(user_input)

    # Build LangChain message history
    langchain_history = []
    for msg in st.session_state.messages[:-1]:
        if msg["role"] == "user":
            langchain_history.append(HumanMessage(content=msg["content"]))
        else:
            langchain_history.append(AIMessage(content=msg["content"]))

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            try:
                response = agent.invoke({
                    "messages": langchain_history + [HumanMessage(content=user_input)]
                })
                # create_agent returns a dict with a "messages" list;
                # the last message is the assistant's reply
                output = response["messages"][-1].content
                print(f'LLM Response = {output}')
            except Exception as e:
                output = f"⚠️ Agent error: {str(e)}"

        st.markdown(output)

    st.session_state.messages.append({"role": "assistant", "content": output})

# ===================== SIDEBAR =====================
with st.sidebar:
    st.header("Controls")
    if st.button(" Clear Conversation", use_container_width=True):
        st.session_state.messages = []
        st.rerun()

    st.divider()
    st.caption("**Model**: Llama 3.3 70B (Groq)")
    st.caption("**Tools**: Web Search • NewsData.io • Calculator • Time")
    st.caption("Built with Streamlit + LangChain + LangGraph")