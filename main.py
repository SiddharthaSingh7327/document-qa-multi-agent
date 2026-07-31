import requests
import streamlit as st

API_URL = "http://localhost:8000"

st.set_page_config(page_title="Document Q&A", page_icon="📄", layout="wide")

if "messages" not in st.session_state:
    st.session_state.messages = []


def get_documents():
    try:
        res = requests.get(f"{API_URL}/documents", timeout=10)
        res.raise_for_status()
        return res.json().get("documents", [])
    except requests.RequestException as e:
        st.error(f"Could not reach the backend: {e}")
        return []


def upload_document(file):
    try:
        files = {"file": (file.name, file.getvalue(), "application/pdf")}
        res = requests.post(f"{API_URL}/upload-document", files=files, timeout=120)
        if res.status_code != 200:
            st.error(res.json().get("detail", "Upload failed."))
            return False
        return True
    except requests.RequestException as e:
        st.error(f"Upload failed: {e}")
        return False


def delete_document(doc_id):
    try:
        res = requests.delete(f"{API_URL}/documents/{doc_id}", timeout=30)
        if res.status_code != 200:
            st.error(res.json().get("detail", "Delete failed."))
    except requests.RequestException as e:
        st.error(f"Delete failed: {e}")


# use_multi_agent param picks between /chat (rag only) and /ask (multi-agent)
def ask_question(message, use_multi_agent):
    endpoint = "/ask" if use_multi_agent else "/chat"
    try:
        res = requests.post(f"{API_URL}{endpoint}", json={"message": message}, timeout=60)
        if res.status_code != 200:
            return None, res.json().get("detail", "Something went wrong.")
        return res.json(), None
    except requests.RequestException as e:
        return None, str(e)


def clear_history():
    try:
        requests.post(f"{API_URL}/clear-history", timeout=10)
    except requests.RequestException:
        pass


with st.sidebar:
    st.header("Documents")

    uploaded_file = st.file_uploader("Add a PDF", type=["pdf"])
    if uploaded_file is not None:
        if st.button("Upload", use_container_width=True):
            with st.spinner("Indexing document..."):
                ok = upload_document(uploaded_file)
            if ok:
                st.success(f"Added {uploaded_file.name}")
                st.rerun()

    st.divider()

    if st.button("New Conversation", use_container_width=True):
        clear_history()
        st.session_state.messages = []
        st.rerun()

    st.divider()

    # new: toggle lets user switch between RAG-only and multi-agent mode
    st.subheader("⚙️ Mode")
    use_multi_agent = st.toggle(
        "Multi-agent mode",
        value=False,
        help="OFF = documents only. ON = router decides between documents and web search."
    )
    if use_multi_agent:
        st.caption("Router will decide: documents or web search.")
    else:
        st.caption("Answers from uploaded documents only.")

    st.divider()

    docs = get_documents()
    if not docs:
        st.caption("No documents uploaded yet.")
    for doc in docs:
        with st.container(border=True):
            st.markdown(f"**{doc['filename']}**")
            st.caption(f"{doc['total_pages']} pages · {doc['total_chunks']} chunks")
            if st.button("Remove", key=f"del_{doc['id']}", use_container_width=True):
                delete_document(doc["id"])
                st.rerun()


st.title("Document Q&A")
# new: caption reflects current mode
if use_multi_agent:
    st.caption("Multi-agent mode: questions are automatically routed to documents or web search.")
else:
    st.caption("Ask questions about your uploaded PDFs. Answers are grounded in document content only.")

for msg in st.session_state.messages:
    with st.chat_message(msg["role"]):
        if msg["role"] == "user":
            st.write(msg["text"])
        else:
            # new: show which agent answered when in multi-agent mode
            if use_multi_agent and msg.get("agent_used"):
                st.caption(f"Answered by: {msg['agent_used']}")
            st.write(msg["answer"])
            sources = msg.get("sources", [])
            if sources:
                with st.expander(f"Sources ({len(sources)})"):
                    for s in sources:
                        st.markdown(f"**{s['filename']}**, page {s['page']}")
                        st.caption(s["preview"])


question = st.chat_input("Ask a question about your documents...")
if question:
    st.session_state.messages.append({"role": "user", "text": question})
    with st.chat_message("user"):
        st.write(question)

    with st.chat_message("assistant"):
        with st.spinner("Thinking..."):
            data, error = ask_question(question, use_multi_agent)  

        if error:
            st.error(error)
        else:
            # new: show agent badge in multi-agent mode
            if use_multi_agent and data.get("agent_used"):
                st.caption(f"Answered by: {data['agent_used']}")
            st.write(data["answer"])
            sources = data.get("sources", [])
            if sources:
                with st.expander(f"Sources ({len(sources)})"):
                    for s in sources:
                        st.markdown(f"**{s['filename']}**, page {s['page']}")
                        st.caption(s["preview"])

            st.session_state.messages.append({"role": "assistant", **data})