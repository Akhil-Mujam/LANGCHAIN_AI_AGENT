🤖 AI Agent Dashboard
An intelligent conversational agent powered by Groq + Llama 3.3 that can search the web, fetch live news, perform calculations, and more — all through a simple chat interface built with Streamlit.

🧠 Architecture Overview
This agent follows the tool-using agent pattern: a large language model acts as the reasoning brain that decides which specialized tool to invoke based on the user's request. Rather than hardcoding logic for every possible query, the LLM dynamically selects the right tool and interprets the result.
User Input
    │
    ▼
┌─────────────────────────┐
│   LLM (Llama 3.3 70B)   │  ← reasons about the task
│   via Groq API           │
└──────────┬──────────────┘
           │ selects tool
    ┌──────┴───────┐
    ▼              ▼
[Web Search]  [NewsData.io]  [Calculator]  [Clock]
    │              │               │           │
    └──────────────┴───────────────┴───────────┘
                        │
                   Tool Result
                        │
                        ▼
               Final Response to User

⚙️ Tech Stack
LayerTechnologyLanguage ModelLlama 3.3 70B (via Groq)Agent FrameworkLangChain + LangGraph (create_agent)Web SearchDuckDuckGo (langchain-community)News APINewsData.ioUIStreamlitEnvironmentPython dotenv

🛠️ Tools Available
ToolDescriptionweb_searchSearches the web via DuckDuckGo for any current informationget_latest_newsFetches top headlines by topic or category (sports, tech, business…)get_location_newsFetches news specific to a city or region (e.g. Chennai, Mumbai)calculatorEvaluates any Python math expressionget_current_timeReturns the current date and time in IST
