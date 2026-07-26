const uploadBtn = document.getElementById("uploadBtn");
const askBtn = document.getElementById("askBtn");

const pdfFile = document.getElementById("pdfFile");
const uploadStatus = document.getElementById("uploadStatus");

const questionInput = document.getElementById("question");

const chatBox = document.getElementById("chatBox");


// ----------------------------
// Add Chat Bubble
// ----------------------------

function addMessage(text, type) {

    const message = document.createElement("div");

    message.classList.add("message");
    message.classList.add(type);

    message.innerHTML = text;

    chatBox.appendChild(message);

    chatBox.scrollTop = chatBox.scrollHeight;

}


// ----------------------------
// Upload PDF
// ----------------------------

uploadBtn.addEventListener("click", async () => {

    const file = pdfFile.files[0];

    if (!file) {

        alert("Please choose a PDF first.");

        return;
    }

    const formData = new FormData();

    formData.append("file", file);

    uploadStatus.innerHTML = "Uploading...";

    try {

        const response = await fetch("/upload", {

            method: "POST",

            body: formData

        });

        const data = await response.json();

        uploadStatus.innerHTML = "✅ PDF Uploaded Successfully";

        loadDocuments();

    }

    catch (error) {

        uploadStatus.innerHTML = "❌ Upload Failed";

        console.error(error);

    }

});



// ----------------------------
// Ask Question
// ----------------------------

askBtn.addEventListener("click", askQuestion);

questionInput.addEventListener("keypress", function(event){

    if(event.key === "Enter"){

        askQuestion();

    }

});



async function askQuestion(){

    const question = questionInput.value.trim();

    if(question===""){

        return;

    }

    addMessage("<strong>You:</strong><br>"+question,"user");

    questionInput.value="";

    addMessage("Thinking...","bot");

    const thinkingBubble = chatBox.lastChild;

    try{

        const response = await fetch("/chat",{

            method:"POST",

            headers:{

                "Content-Type":"application/json"

            },

            body:JSON.stringify({

                question:question

            })

        });

        const data = await response.json();

        const formatted = data.answer
            .replace(/\\(?!n)/g, "")
            .replace(/\\n/g, "<br>")
            .replace(/\*\*(.+?)\*\*/g, "<strong>$1</strong>");

        const tag = data.router_decision === "DOCUMENT"
            ? "<span class=\"answer-tag retrieved\">Retrieved</span>"
            : "<span class=\"answer-tag general\">General</span>";

        thinkingBubble.innerHTML =
            "<strong>KnowledgeHub AI:</strong><br><br>" +
            formatted +
            "<br>" + tag;

    }

    catch(error){

        thinkingBubble.innerHTML =
            "❌ Error communicating with server.";

        console.error(error);

    }

}


// ----------------------------
// Load Documents
// ----------------------------

const documentsList = document.getElementById("documentsList");

async function loadDocuments(){

    documentsList.innerHTML = "<p class=\"empty-state\">Loading...</p>";

    try{

        const response = await fetch("/documents");

        const docs = await response.json();

        if(!docs || docs.length===0){

            documentsList.innerHTML =
                "<p class=\"empty-state\">No documents uploaded yet.</p>";

            return;

        }

        documentsList.innerHTML = "";

        for(const doc of docs){

            const item = document.createElement("div");

            item.className = "doc-item";

            item.innerHTML =
                "<div class=\"doc-info\">" +
                    "<span class=\"doc-name\">" + doc.filename + "</span>" +
                    "<span class=\"doc-meta\">" +
                        (doc.pages ? doc.pages + " pages · " : "") +
                        doc.chunks + " chunks" +
                    "</span>" +
                "</div>" +
                "<button class=\"delete-btn\" data-filename=\"" + doc.filename + "\">Delete</button>";

            item.querySelector(".delete-btn").addEventListener("click", function(){

                deleteDocument(this.dataset.filename);

            });

            documentsList.appendChild(item);

        }

    }
    catch(error){

        documentsList.innerHTML =
            "<p class=\"empty-state\">Failed to load documents.</p>";

        console.error(error);

    }

}


// ----------------------------
// Delete Document
// ----------------------------

async function deleteDocument(filename){

    if(!confirm("Delete \"" + filename + "\"?")){

        return;

    }

    try{

        const response = await fetch("/documents/" + encodeURIComponent(filename), {

            method: "DELETE"

        });

        const data = await response.json();

        loadDocuments();

    }
    catch(error){

        alert("Failed to delete document.");

        console.error(error);

    }

}


// ----------------------------
// Init
// ----------------------------

loadDocuments();