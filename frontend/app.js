// Frontend Logic for AETHER RAG Knowledge Copilot

// Global State
let documentList = [];
let isUploading = false;
let isQuerying = false;

// DOM Elements
const dropzone = document.getElementById("dropzone");
const fileInput = document.getElementById("file-input");
const uploadProgressContainer = document.getElementById("upload-progress-container");
const progressFilename = document.getElementById("progress-filename");
const progressStatus = document.getElementById("progress-status");
const progressBarFill = document.getElementById("progress-bar-fill");
const docCountBadge = document.getElementById("doc-count");
const documentListEl = document.getElementById("document-list");
const chatContainer = document.getElementById("chat-container");
const chatInput = document.getElementById("chat-input");
const welcomeScreen = document.getElementById("welcome-screen");
const infoModal = document.getElementById("info-modal");

// Settings Elements
const llmProvider = document.getElementById("llm-provider");
const apiKey = document.getElementById("api-key");
const modelName = document.getElementById("model-name");
const ollamaUrl = document.getElementById("ollama-url");
const apiKeyGroup = document.getElementById("api-key-group");
const apiKeyLabel = document.getElementById("api-key-label");
const modelNameGroup = document.getElementById("model-name-group");
const modelHelper = document.getElementById("model-helper");
const ollamaUrlGroup = document.getElementById("ollama-url-group");

// Initialize on Load
window.addEventListener("DOMContentLoaded", () => {
    // Load Settings from LocalStorage
    loadSettings();
    
    // Fetch Indexed Documents
    fetchDocuments();
    
    // Set up Drag and Drop Event Listeners
    setupDragAndDrop();
    
    // Auto-grow input box setup
    autoGrowTextarea(chatInput);
    
    // Initialize Lucide Icons
    lucide.createIcons();
});

// --- Settings Management ---

function saveSettings() {
    const provider = llmProvider.value;
    localStorage.setItem("aether_provider", provider);
    localStorage.setItem(`aether_key_${provider}`, apiKey.value);
    localStorage.setItem(`aether_model_${provider}`, modelName.value);
    localStorage.setItem("aether_ollama_url", ollamaUrl.value);
}

function loadSettings() {
    const provider = localStorage.getItem("aether_provider") || "hf_api";
    llmProvider.value = provider;
    
    // Load saved inputs for this provider
    apiKey.value = localStorage.getItem(`aether_key_${provider}`) || "";
    modelName.value = localStorage.getItem(`aether_model_${provider}`) || "";
    ollamaUrl.value = localStorage.getItem("aether_ollama_url") || "http://localhost:11434";
    
    onProviderChange();
}

function onProviderChange() {
    const provider = llmProvider.value;
    
    // Save current values to localStorage before switching
    const prevProvider = localStorage.getItem("aether_provider");
    if (prevProvider) {
        localStorage.setItem(`aether_key_${prevProvider}`, apiKey.value);
        localStorage.setItem(`aether_model_${prevProvider}`, modelName.value);
    }
    
    // Set active provider in storage
    localStorage.setItem("aether_provider", provider);
    
    // Reload saved parameters for the newly selected provider
    apiKey.value = localStorage.getItem(`aether_key_${provider}`) || "";
    modelName.value = localStorage.getItem(`aether_model_${provider}`) || "";
    
    // Configure visible fields depending on selected provider
    if (provider === "local_hf") {
        apiKeyGroup.classList.add("hidden");
        modelNameGroup.classList.remove("hidden");
        ollamaUrlGroup.classList.add("hidden");
        modelName.placeholder = "e.g. TinyLlama/TinyLlama-1.1B-Chat-v1.0";
        modelHelper.textContent = "HuggingFace model id. Model will be downloaded locally on first run.";
    } else if (provider === "ollama") {
        apiKeyGroup.classList.add("hidden");
        modelNameGroup.classList.remove("hidden");
        ollamaUrlGroup.classList.remove("hidden");
        modelName.placeholder = "e.g. mistral";
        modelHelper.textContent = "Specify the exact model installed in your Ollama library.";
    } else {
        apiKeyGroup.classList.remove("hidden");
        modelNameGroup.classList.remove("hidden");
        ollamaUrlGroup.classList.add("hidden");
        
        if (provider === "hf_api") {
            apiKeyLabel.textContent = "Hugging Face API Token";
            apiKey.placeholder = "hf_... (optional for free tier)";
            modelName.placeholder = "e.g. mistralai/Mistral-7B-Instruct-v0.3";
            modelHelper.textContent = "Any text-generation model hosted on Hugging Face Hub.";
        } else if (provider === "gemini") {
            apiKeyLabel.textContent = "Gemini API Key";
            apiKey.placeholder = "AIzaSy... (required)";
            modelName.placeholder = "e.g. gemini-1.5-flash";
            modelHelper.textContent = "Model identifier from Google AI Studio.";
        } else if (provider === "openai") {
            apiKeyLabel.textContent = "OpenAI API Key";
            apiKey.placeholder = "sk-proj-... (required)";
            modelName.placeholder = "e.g. gpt-4o-mini";
            modelHelper.textContent = "Model identifier from OpenAI Platform.";
        }
    }
    
    // Add event listeners to input fields to auto-save on typing
    [apiKey, modelName, ollamaUrl].forEach(input => {
        input.oninput = saveSettings;
    });
}

function togglePasswordVisibility(inputId) {
    const input = document.getElementById(inputId);
    const eye = document.getElementById(`${inputId}-eye`);
    if (input.type === "password") {
        input.type = "text";
        eye.setAttribute("data-lucide", "eye-off");
    } else {
        input.type = "password";
        eye.setAttribute("data-lucide", "eye");
    }
    lucide.createIcons();
}

// --- Drag & Drop Document Handling ---

function setupDragAndDrop() {
    const preventDefaults = (e) => {
        e.preventDefault();
        e.stopPropagation();
    };

    ['dragenter', 'dragover', 'dragleave', 'drop'].forEach(eventName => {
        dropzone.addEventListener(eventName, preventDefaults, false);
    });

    ['dragenter', 'dragover'].forEach(eventName => {
        dropzone.addEventListener(eventName, () => {
            dropzone.classList.add("drag-over");
        }, false);
    });

    ['dragleave', 'drop'].forEach(eventName => {
        dropzone.addEventListener(eventName, () => {
            dropzone.classList.remove("drag-over");
        }, false);
    });

    dropzone.addEventListener('drop', (e) => {
        const dt = e.dataTransfer;
        const files = dt.files;
        if (files.length > 0) {
            uploadFile(files[0]);
        }
    }, false);
}

function triggerFileSelect() {
    fileInput.click();
}

function handleFileSelect(event) {
    const files = event.target.files;
    if (files.length > 0) {
        uploadFile(files[0]);
    }
}

function uploadFile(file) {
    if (isUploading) return;
    
    // Validate file extensions
    const ext = file.name.split('.').pop().toLowerCase();
    if (!['pdf', 'docx', 'doc', 'txt'].includes(ext)) {
        alert("Unsupported file format. Please upload PDF, DOCX, or TXT documents.");
        return;
    }
    
    // Validate file size (15MB max)
    if (file.size > 15 * 1024 * 1024) {
        alert("File size exceeds the 15MB limit.");
        return;
    }
    
    isUploading = true;
    updateAppStatus("busy", "Ingesting document...");
    
    // Show progress container
    uploadProgressContainer.classList.remove("hidden");
    progressFilename.textContent = file.name;
    progressStatus.textContent = "0%";
    progressBarFill.style.width = "0%";
    
    const formData = new FormData();
    formData.append("file", file);
    
    const xhr = new XMLHttpRequest();
    xhr.open("POST", "/api/upload", true);
    
    // Track upload progress
    xhr.upload.onprogress = (e) => {
        if (e.lengthComputable) {
            const percentComplete = Math.round((e.loaded / e.total) * 100);
            // Limit to 95% until backend processing is complete
            const displayPercent = Math.min(percentComplete, 95);
            progressStatus.textContent = `${displayPercent}%`;
            progressBarFill.style.width = `${displayPercent}%`;
        }
    };
    
    xhr.onload = () => {
        isUploading = false;
        progressBarFill.style.width = "100%";
        progressStatus.textContent = "100%";
        
        if (xhr.status === 200) {
            const response = JSON.parse(xhr.responseText);
            progressStatus.textContent = "Indexed!";
            updateAppStatus("online", "Ready");
            
            // Reload document list
            fetchDocuments();
            
            // Hide progress container after 2 seconds
            setTimeout(() => {
                uploadProgressContainer.classList.add("hidden");
            }, 2500);
        } else {
            let errorMsg = "Upload failed.";
            try {
                const err = JSON.parse(xhr.responseText);
                errorMsg = err.detail || errorMsg;
            } catch(e) {}
            
            progressStatus.textContent = "Error";
            progressBarFill.style.backgroundColor = "var(--color-red)";
            alert(`Error: ${errorMsg}`);
            updateAppStatus("online", "Ready");
            
            setTimeout(() => {
                uploadProgressContainer.classList.add("hidden");
                progressBarFill.style.backgroundColor = ""; // Reset color
            }, 5000);
        }
        fileInput.value = ""; // Clear file input
    };
    
    xhr.onerror = () => {
        isUploading = false;
        progressStatus.textContent = "Network Error";
        progressBarFill.style.backgroundColor = "var(--color-red)";
        updateAppStatus("online", "Ready");
    };
    
    xhr.send(formData);
}

// --- Document Inventory Management ---

async function fetchDocuments() {
    try {
        const response = await fetch("/api/documents");
        if (response.ok) {
            const data = await response.json();
            documentList = data.documents || [];
            renderDocumentList();
        }
    } catch (e) {
        console.error("Failed to load documents list", e);
    }
}

function renderDocumentList() {
    docCountBadge.textContent = `${documentList.length} ${documentList.length === 1 ? 'file' : 'files'}`;
    
    if (documentList.length === 0) {
        documentListEl.innerHTML = `<li class="empty-list-msg">No files indexed yet</li>`;
        return;
    }
    
    documentListEl.innerHTML = "";
    documentList.forEach(doc => {
        const item = document.createElement("li");
        item.className = "document-item";
        
        const sizeKB = (doc.size_bytes / 1024).toFixed(1);
        const fileExt = doc.name.split('.').pop().toUpperCase();
        
        item.innerHTML = `
            <div class="doc-info">
                <i data-lucide="file-text"></i>
                <div class="doc-details">
                    <span class="doc-name" title="${doc.name}">${doc.name}</span>
                    <span class="doc-meta">${fileExt} • ${sizeKB} KB</span>
                </div>
            </div>
            <button class="btn-delete" onclick="deleteDocument('${doc.name}')" title="Delete file">
                <i data-lucide="trash"></i>
            </button>
        `;
        documentListEl.appendChild(item);
    });
    
    lucide.createIcons();
}

async function deleteDocument(filename) {
    if (!confirm(`Are you sure you want to remove '${filename}' from the Knowledge Base?`)) return;
    
    updateAppStatus("busy", "Updating database...");
    try {
        const response = await fetch(`/api/documents/${encodeURIComponent(filename)}`, {
            method: "DELETE"
        });
        
        if (response.ok) {
            fetchDocuments();
        } else {
            const err = await response.json();
            alert(`Failed to delete document: ${err.detail || "Unknown error"}`);
        }
    } catch (e) {
        alert("Network error deleting document.");
    } finally {
        updateAppStatus("online", "Ready");
    }
}

async function clearKnowledgeBase() {
    if (!confirm("Are you sure you want to wipe out the ENTIRE Knowledge Base? This deletes all files and resets the FAISS database.")) return;
    
    updateAppStatus("busy", "Wiping database...");
    try {
        const response = await fetch("/api/clear", {
            method: "POST"
        });
        
        if (response.ok) {
            fetchDocuments();
            // Clear chat feed and restore welcome screen
            chatContainer.innerHTML = "";
            chatContainer.appendChild(welcomeScreen);
            welcomeScreen.classList.remove("hidden");
        } else {
            const err = await response.json();
            alert(`Failed to reset database: ${err.detail || "Unknown error"}`);
        }
    } catch(e) {
        alert("Network error resetting database.");
    } finally {
        updateAppStatus("online", "Ready");
    }
}

// --- Chat QA Interface ---

function autoGrowTextarea(element) {
    element.style.height = "auto";
    element.style.height = (element.scrollHeight) + "px";
}

function handleInputKeydown(event) {
    // Submit on Enter without shift
    if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        submitQuery();
    }
}

function useStarterPrompt(promptText) {
    chatInput.value = promptText;
    chatInput.focus();
    autoGrowTextarea(chatInput);
}

function submitQuery() {
    const queryText = chatInput.value.trim();
    if (!queryText || isQuerying) return;
    
    // Hide Welcome screen on first prompt
    welcomeScreen.classList.add("hidden");
    
    // Add user message to feed
    appendMessage("user", queryText);
    
    // Clear input field and reset height
    chatInput.value = "";
    autoGrowTextarea(chatInput);
    
    // Add assistant skeleton loader
    const skeletonId = appendSkeletonMessage();
    
    // Send API Request
    isQuerying = true;
    updateAppStatus("busy", "Thinking...");
    
    const requestData = {
        query: queryText,
        provider: llmProvider.value,
        apiKey: apiKey.value,
        modelName: modelName.value,
        ollamaUrl: ollamaUrl.value
    };
    
    fetch("/api/query", {
        method: "POST",
        headers: {
            "Content-Type": "application/json"
        },
        body: JSON.stringify(requestData)
    })
    .then(async response => {
        isQuerying = false;
        updateAppStatus("online", "Ready");
        
        // Remove skeleton
        removeSkeletonMessage(skeletonId);
        
        if (response.ok) {
            const data = await response.json();
            appendMessage("assistant", data.answer, data.sources);
        } else {
            const err = await response.json();
            appendMessage("assistant", `Error generating response: ${err.detail || "Unknown error occurred."}`);
        }
    })
    .catch(error => {
        isQuerying = false;
        updateAppStatus("online", "Ready");
        removeSkeletonMessage(skeletonId);
        appendMessage("assistant", `Network error: Failed to connect to server backend. Please ensure the backend server is running.`);
    });
}

function appendMessage(sender, text, sources = []) {
    const msgDiv = document.createElement("div");
    msgDiv.className = `chat-message ${sender}`;
    
    const avatarIcon = sender === "user" ? "user" : "cpu";
    
    // Clean text by replacing markdown codeblocks for basic HTML representation
    const formattedText = formatMarkdown(text);
    
    let sourcesHtml = "";
    if (sender === "assistant" && sources && sources.length > 0) {
        const uniqueId = `sources-${Math.random().toString(36).substr(2, 9)}`;
        
        let cardsHtml = "";
        sources.forEach(src => {
            cardsHtml += `
                <div class="source-card">
                    <div class="source-card-header">
                        <span class="source-file"><i data-lucide="file"></i> ${src.source}</span>
                        <span class="source-score">${Math.round(src.score * 100)}% Match</span>
                    </div>
                    <div class="source-snippet">${escapeHtml(src.content)}</div>
                </div>
            `;
        });
        
        sourcesHtml = `
            <div class="sources-header" onclick="toggleSources('${uniqueId}')" id="hdr-${uniqueId}">
                <i data-lucide="chevron-right"></i>
                <span>Retrieved ${sources.length} sources (Inspect Pipeline)</span>
            </div>
            <div class="sources-container" id="${uniqueId}">
                ${cardsHtml}
            </div>
        `;
    }
    
    msgDiv.innerHTML = `
        <div class="message-avatar">
            <i data-lucide="${avatarIcon}"></i>
        </div>
        <div class="message-bubble-wrapper">
            <div class="message-bubble">
                ${formattedText}
            </div>
            ${sourcesHtml}
        </div>
    `;
    
    chatContainer.appendChild(msgDiv);
    lucide.createIcons();
    
    // Scroll chat to bottom
    chatContainer.scrollTop = chatContainer.scrollHeight;
}

function appendSkeletonMessage() {
    const skeletonId = `skeleton-${Date.now()}`;
    const msgDiv = document.createElement("div");
    msgDiv.className = "chat-message assistant";
    msgDiv.id = skeletonId;
    
    msgDiv.innerHTML = `
        <div class="message-avatar">
            <i data-lucide="cpu"></i>
        </div>
        <div class="message-bubble-wrapper" style="width: 100%;">
            <div class="message-bubble" style="width: 100%;">
                <div class="skeleton-loader">
                    <div class="skeleton-line"></div>
                    <div class="skeleton-line medium"></div>
                    <div class="skeleton-line short"></div>
                </div>
            </div>
        </div>
    `;
    
    chatContainer.appendChild(msgDiv);
    lucide.createIcons();
    chatContainer.scrollTop = chatContainer.scrollHeight;
    return skeletonId;
}

function removeSkeletonMessage(id) {
    const el = document.getElementById(id);
    if (el) el.remove();
}

function toggleSources(containerId) {
    const header = document.getElementById(`hdr-${containerId}`);
    const container = document.getElementById(containerId);
    
    if (header.classList.contains("open")) {
        header.classList.remove("open");
        container.style.display = "none";
    } else {
        header.classList.add("open");
        container.style.display = "grid";
    }
}

// --- Formatting Helpers ---

function formatMarkdown(text) {
    // Escape HTML first to prevent XSS
    let escaped = escapeHtml(text);
    
    // Replace Code Blocks (```code```)
    escaped = escaped.replace(/```([\s\S]*?)```/g, (match, code) => {
        return `<pre><code>${code.trim()}</code></pre>`;
    });
    
    // Replace Inline Code (`code`)
    escaped = escaped.replace(/`([^`]+)`/g, '<code>$1</code>');
    
    // Replace Bold (**bold**)
    escaped = escaped.replace(/\*\*([^*]+)\*\*/g, '<strong>$1</strong>');
    
    // Replace Bullet Points (- list)
    escaped = escaped.replace(/^\s*-\s+(.+)$/gm, '<li>$1</li>');
    escaped = escaped.replace(/(<li>.*<\/li>)/s, '<ul>$1</ul>');
    
    // Replace Line breaks
    escaped = escaped.replace(/\n/g, '<br>');
    
    return escaped;
}

function escapeHtml(text) {
    const div = document.createElement('div');
    div.innerText = text;
    return div.innerHTML;
}

// --- Window & Layout UI controls ---

function toggleCard(cardId) {
    const card = document.getElementById(cardId);
    card.classList.toggle("open");
}

function toggleSidebar() {
    const sidebar = document.querySelector(".sidebar");
    sidebar.classList.toggle("open");
}

function updateAppStatus(state, text) {
    const indicator = document.querySelector(".status-indicator");
    const statusText = document.getElementById("status-text");
    
    indicator.className = `status-indicator ${state}`;
    statusText.textContent = text;
}

function showSystemPromptInfo() {
    infoModal.classList.remove("hidden");
}

function closeModal() {
    infoModal.classList.add("hidden");
}
