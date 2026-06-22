import streamlit as st
import os

from module.pdf_loader import load_pdf
from module.text_splitter import split_documents
from module.vector_store import get_embedding_model
from module.rag_chain import get_llm

from langchain_community.vectorstores import Chroma


# --------------------------------------------------
# Page Config
# --------------------------------------------------

st.set_page_config(
    page_title="AI Study Buddy",
    page_icon="📚",
    layout="wide"
)

st.title("AI Study Buddy 📚")


# --------------------------------------------------
# Sidebar
# --------------------------------------------------

mode = st.sidebar.selectbox(
    "Choose Mode",
    [
        "Ask Questions",
        "Generate Quiz"
    ]
)


# --------------------------------------------------
# Session State
# --------------------------------------------------

if "messages" not in st.session_state:
    st.session_state.messages = []


# --------------------------------------------------
# Upload PDF
# --------------------------------------------------

uploaded_file = st.file_uploader(
    "Upload your PDF",
    type=["pdf"]
)


# --------------------------------------------------
# If PDF Uploaded
# --------------------------------------------------

if uploaded_file:

    # Save PDF

    save_path = os.path.join(
        "data",
        uploaded_file.name
    )

    with open(save_path, "wb") as f:
        f.write(
            uploaded_file.getbuffer()
        )

    # --------------------------------------------------
    # Process PDF only once
    # --------------------------------------------------

    if "retriever" not in st.session_state:

        with st.spinner("Processing PDF..."):

            # Load PDF

            documents = load_pdf(
                save_path
            )

            # Split into chunks

            chunks = split_documents(
                documents
            )

            # Embeddings

            embeddings = get_embedding_model()

            # ChromaDB

            vector_store = Chroma.from_documents(
                documents=chunks,
                embedding=embeddings
            )

            # Retriever

            retriever = vector_store.as_retriever(
                search_type="mmr",
                search_kwargs={
                    "k": 5,
                    "fetch_k": 10
                }
            )

            st.session_state.retriever = retriever

        st.success(
            "PDF processed successfully!"
        )

    # --------------------------------------------------
    # Load Retriever & LLM
    # --------------------------------------------------

    retriever = st.session_state.retriever

    llm = get_llm()

    # ==================================================
    # ASK QUESTIONS MODE
    # ==================================================

    if mode == "Ask Questions":

        # Display old chat messages

        for message in st.session_state.messages:

            with st.chat_message(
                message["role"]
            ):
                st.write(
                    message["content"]
                )

        # Chat Input

        question = st.chat_input(
            "Ask anything about your PDF..."
        )

        if question:

            # User Message

            with st.chat_message("user"):
                st.write(question)

            st.session_state.messages.append(
                {
                    "role": "user",
                    "content": question
                }
            )

            # Retrieve relevant chunks

            docs = retriever.invoke(
                question
            )

            context = "\n\n".join(
                [
                    doc.page_content
                    for doc in docs
                ]
            )

            # Prompt

            prompt = f"""
            You are an AI Study Assistant.

            Answer ONLY using the information
            provided in the context.

            Rules:

            1. Write answers in readable paragraphs.
            2. Use bullet points when needed.
            3. Do NOT use code blocks.
            4. If answer is not present in context,
               say:
               "I could not find the answer in the uploaded document."

            Context:
            {context}

            Question:
            {question}

            Answer:
            """

            # Generate Answer

            with st.spinner("Thinking..."):

                response = llm.invoke(
                    prompt
                )

                answer = response.content

            # Assistant Message

            with st.chat_message(
                "assistant"
            ):
                st.write(answer)

            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": answer
                }
            )

    # ==================================================
    # QUIZ MODE
    # ==================================================

    elif mode == "Generate Quiz":

        st.subheader("📋 Quiz Generator")

        if st.button("Generate Quiz"):

            docs = retriever.invoke(
                "Generate a quiz covering all major topics from this document"
            )

            context = "\n\n".join(
                [doc.page_content for doc in docs]
            )

            quiz_prompt = f"""
    You are an expert teacher.

    Using ONLY the context below, generate exactly 5 multiple-choice questions.

    Rules:
    1. Generate exactly 5 questions.
    2. Each question must have exactly 4 options.
    3. Use options A, B, C and D only.
    4. Only ONE option should be correct.
    5. Questions should be clear and concise.
    6. Do NOT repeat questions.
    7. Do NOT reveal answers with the questions.
    8. Do NOT provide explanations.
    9. At the end create a separate ANSWERS section.

    Format EXACTLY like this:

    Q1. Question text

    A. Option A
    B. Option B
    C. Option C
    D. Option D

    Q2. Question text

    A. Option A
    B. Option B
    C. Option C
    D. Option D

    Q3. Question text

    A. Option A
    B. Option B
    C. Option C
    D. Option D

    Q4. Question text

    A. Option A
    B. Option B
    C. Option C
    D. Option D

    Q5. Question text

    A. Option A
    B. Option B
    C. Option C
    D. Option D

    ANSWERS:
    Q1: A
    Q2: B
    Q3: C
    Q4: D
    Q5: A

    Context:
    {context}
    """

            with st.spinner("Generating Quiz..."):

                response = llm.invoke(
                    quiz_prompt
                )

            quiz_text = response.content

            try:

                quiz_part, answer_part = quiz_text.split(
                    "ANSWERS:"
                )

                st.session_state.quiz = quiz_part
                st.session_state.answers = answer_part

            except:

                st.session_state.quiz = quiz_text
                st.session_state.answers = (
                    "Answers could not be extracted."
                )

        # --------------------------------------
        # Display Quiz
        # --------------------------------------

        if "quiz" in st.session_state:

            st.markdown("## Generated Quiz")

            st.markdown(
                st.session_state.quiz
            )

            if st.button("Show Answers"):

                st.success("Correct Answers")

                st.markdown(
                    st.session_state.answers
                )