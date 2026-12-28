const byId = (id) => document.getElementById(id);
const pdfFile = byId("pdfFile");
const uploadButton = byId("uploadBtn");
const uploadStatus = byId("uploadStatus");
const documentsList = byId("documentsList");
const chatBox = byId("chatBox");
const questionInput = byId("question");
const askButton = byId("askBtn");

let sessionId = null;

/** Creates an element. Text is always set as text, never as HTML. */
function element(tag, className = "", text = "") {
    const node = document.createElement(tag);
    node.className = className;
    node.textContent = text;
    return node;
}

/** Calls the API and turns error replies into errors with a readable message. */
async function request(path, options) {
    let response;
    try {
        response = await fetch(path, options);
    } catch {
        throw new Error("The server cannot be reached.");
    }
    if (response.status === 204) {
        return null;
    }
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
        throw new Error(typeof data.detail === "string" ? data.detail : "The request was not accepted.");
    }
    return data;
}

async function uploadDocument() {
    const file = pdfFile.files[0];
    if (!file) {
        uploadStatus.textContent = "Choose a PDF first.";
        return;
    }
    const form = new FormData();
    form.append("file", file);
    uploadButton.disabled = true;
    uploadStatus.textContent = `Reading ${file.name}…`;
    try {
        await request("/upload", { method: "POST", body: form });
        uploadStatus.textContent = `${file.name} is ready.`;
        pdfFile.value = "";
        await loadDocuments();
    } catch (error) {
        uploadStatus.textContent = error.message;
    } finally {
        uploadButton.disabled = false;
    }
}

function documentRow({ filename, pages, chunks }) {
    const row = element("div", "doc-item");
    const info = element("div", "doc-info");
    info.append(
        element("span", "doc-name", filename),
        element("span", "doc-meta", `${pages} page${pages === 1 ? "" : "s"} · ${chunks} chunk${chunks === 1 ? "" : "s"}`),
    );
    const remove = element("button", "delete-btn", "Delete");
    remove.type = "button";
    remove.setAttribute("aria-label", `Delete ${filename}`);
    remove.addEventListener("click", () => deleteDocument(filename));
    row.append(info, remove);
    return row;
}

async function loadDocuments() {
    try {
        const documents = await request("/documents");
        documentsList.replaceChildren(
            ...(documents.length
                ? documents.map(documentRow)
                : [element("p", "empty-state", "No documents uploaded yet.")]),
        );
    } catch (error) {
        documentsList.replaceChildren(element("p", "empty-state", error.message));
    }
}

async function deleteDocument(filename) {
    if (!confirm(`Delete "${filename}"?`)) {
        return;
    }
    try {
        await request(`/documents/${encodeURIComponent(filename)}`, { method: "DELETE" });
    } catch (error) {
        uploadStatus.textContent = error.message;
    }
    await loadDocuments();
}

function addMessage(author, text, type) {
    const bubble = element("div", `message ${type}`);
    const body = element("div", "message-text", text);
    bubble.append(element("strong", "", author), body);
    chatBox.append(bubble);
    chatBox.scrollTop = chatBox.scrollHeight;
    return { bubble, body };
}

async function ask(event) {
    event.preventDefault();
    const question = questionInput.value.trim();
    if (!question) {
        return;
    }
    addMessage("You", question, "user");
    questionInput.value = "";
    askButton.disabled = true;
    const { bubble, body } = addMessage("KnowledgeHub", "Thinking…", "bot");
    try {
        const reply = await request("/chat", {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ question, session_id: sessionId }),
        });
        sessionId = reply.session_id;
        body.textContent = reply.answer;
        for (const { filename, page } of reply.sources) {
            bubble.append(element("span", "answer-tag retrieved", `${filename}, p. ${page}`));
        }
    } catch (error) {
        body.textContent = error.message;
    } finally {
        askButton.disabled = false;
        chatBox.scrollTop = chatBox.scrollHeight;
    }
}

uploadButton.addEventListener("click", uploadDocument);
byId("askForm").addEventListener("submit", ask);
loadDocuments();
