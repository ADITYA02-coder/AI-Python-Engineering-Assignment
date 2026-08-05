import streamlit as st

from app.rag import (
    retrieve_documents,
    build_context,
)

from app.llm import generate_answer


# -------------------------------------------------
# PAGE CONFIG
# -------------------------------------------------

st.set_page_config(
    page_title="Legal RAG Assistant",
    page_icon="⚖️",
    layout="wide",
)


# -------------------------------------------------
# SESSION STATE
# -------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []


# -------------------------------------------------
# HEADER
# -------------------------------------------------

st.title("⚖️ Legal Document RAG Assistant")

st.caption(
    "Ask questions from the supplied Supreme Court legal documents. "
    "Answers are generated only from retrieved document context."
)


# -------------------------------------------------
# SIDEBAR
# -------------------------------------------------

with st.sidebar:

    st.header("About")

    st.write(
        """
        This application uses Retrieval-Augmented Generation (RAG)
        to answer questions from a collection of legal documents.
        """
    )

    st.divider()

    st.subheader("RAG Pipeline")

    st.write(
        """
        📄 PDF Documents

        ↓

        🔤 Text Extraction

        ↓

        🧩 Chunking

        ↓

        🧠 Sentence Transformers

        ↓

        🔎 Qdrant Retrieval

        ↓

        🤖 OpenRouter LLM

        ↓

        📚 Source Citations
        """
    )

    st.divider()

    st.subheader("Configuration")

    st.write(
        "Top-K Retrieval: 5"
    )

    st.write(
        "Similarity Threshold: 0.50"
    )

    st.divider()

    if st.button(
        "🗑️ Clear Conversation",
        use_container_width=True,
    ):

        st.session_state.messages = []

        st.rerun()


# -------------------------------------------------
# CHAT HISTORY
# -------------------------------------------------

for message in st.session_state.messages:

    with st.chat_message(message["role"]):

        st.markdown(
            message["content"]
        )

        if (
            message["role"] == "assistant"
            and "sources" in message
        ):

            with st.expander("📚 Sources"):

                for index, source in enumerate(
                    message["sources"],
                    start=1,
                ):

                    st.markdown(
                        f"### Source {index}"
                    )

                    st.write(
                        f"**Document:** "
                        f"{source['document_name']}"
                    )

                    col1, col2, col3 = st.columns(3)

                    with col1:

                        st.metric(
                            "Printed Page",
                            source[
                                "printed_page_number"
                            ],
                        )

                    with col2:

                        st.metric(
                            "PDF Page",
                            source[
                                "pdf_page_number"
                            ],
                        )

                    with col3:

                        st.metric(
                            "Similarity",
                            f"{source['score']:.4f}",
                        )

                    st.write(
                        source["text"]
                    )

                    st.divider()


# -------------------------------------------------
# QUESTION INPUT
# -------------------------------------------------

question = st.chat_input(
    "Ask a legal question..."
)


# -------------------------------------------------
# PROCESS QUESTION
# -------------------------------------------------

if question:

    question = question.strip()

    if not question:
        st.warning(
            "Please enter a legal question."
        )
        st.stop()


    # -------------------------------------------------
    # USER MESSAGE
    # -------------------------------------------------

    st.session_state.messages.append(
        {
            "role": "user",
            "content": question,
        }
    )

    with st.chat_message("user"):

        st.markdown(question)


    # -------------------------------------------------
    # RETRIEVAL
    # -------------------------------------------------

    with st.chat_message("assistant"):

        with st.spinner(
            "🔎 Searching legal documents..."
        ):

            results = retrieve_documents(
                question
            )


        if not results:

            answer = (
                "I'm sorry, but this information "
                "is not available in the supplied documents."
            )

            st.error(answer)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer,
                    "sources": [],
                }
            )

            st.stop()


        # -------------------------------------------------
        # BUILD CONTEXT
        # -------------------------------------------------

        context = build_context(
            results
        )


        # -------------------------------------------------
        # GENERATE ANSWER
        # -------------------------------------------------

        with st.spinner(
            "🤖 Generating grounded answer..."
        ):

            try:

                answer = generate_answer(
                    question=question,
                    context=context,
                )

            except Exception as error:

                st.error(
                    f"OpenRouter request failed: {error}"
                )

                st.stop()


        # -------------------------------------------------
        # DISPLAY ANSWER
        # -------------------------------------------------

        st.markdown(answer)


        # -------------------------------------------------
        # SOURCE DATA
        # -------------------------------------------------

        sources = []

        for result in results:

            payload = result.payload

            sources.append(
                {
                    "document_name":
                        payload[
                            "document_name"
                        ],

                    "pdf_page_number":
                        payload[
                            "pdf_page_number"
                        ],

                    "printed_page_number":
                        payload[
                            "printed_page_number"
                        ],

                    "chunk_index":
                        payload[
                            "chunk_index"
                        ],

                    "score":
                        result.score,

                    "text":
                        payload["text"],
                }
            )


        # -------------------------------------------------
        # DISPLAY SOURCES
        # -------------------------------------------------

        with st.expander(
            "📚 View Sources"
        ):

            for index, source in enumerate(
                sources,
                start=1,
            ):

                st.markdown(
                    f"### Source {index}"
                )

                col1, col2, col3 = st.columns(3)

                with col1:

                    st.metric(
                        "Printed Page",
                        source[
                            "printed_page_number"
                        ],
                    )

                with col2:

                    st.metric(
                        "PDF Page",
                        source[
                            "pdf_page_number"
                        ],
                    )

                with col3:

                    st.metric(
                        "Similarity",
                        f"{source['score']:.4f}",
                    )

                st.write(
                    f"**Document:** "
                    f"{source['document_name']}"
                )

                st.write(
                    source["text"]
                )

                st.divider()


        # -------------------------------------------------
        # SAVE ASSISTANT MESSAGE
        # -------------------------------------------------

        st.session_state.messages.append(
            {
                "role": "assistant",
                "content": answer,
                "sources": sources,
            }
        )