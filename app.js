const STORAGE_KEY = "vamica-gpt-conversation-v1";
const MAX_MESSAGES = 100;
const WELCOME_MESSAGE = {
  role: "assistant",
  content: "Welcome. I'm VAMICA GPT, a tiny language model trained from random initialization. Train the model with your text first, then ask me what it has learned.",
  timestamp: new Date().toISOString(),
};

const elements = {
  form: document.querySelector("#chat-form"),
  input: document.querySelector("#message-input"),
  sendButton: document.querySelector("#send-button"),
  newChatButton: document.querySelector("#new-chat-button"),
  installButton: document.querySelector("#install-button"),
  messages: document.querySelector("#messages"),
  conversationScroll: document.querySelector("#conversation-scroll"),
  welcomePanel: document.querySelector("#welcome-panel"),
  promptArea: document.querySelector("#prompt-area"),
  statusMessage: document.querySelector("#storage-status"),
  modelStatus: document.querySelector("#model-status"),
  modelIndicator: document.querySelector("#model-indicator"),
  modelSummary: document.querySelector("#model-summary"),
  modelDetails: document.querySelector("#model-details"),
};

let messages = loadMessages();
let replyPending = false;
let modelReady = false;
let installPrompt = null;

function setStatus(message, isError = false) {
  elements.statusMessage.textContent = message;
  elements.statusMessage.dataset.error = String(isError);
  elements.modelIndicator.classList.toggle("status-dot--error", isError);
}

function isValidMessage(message) {
  return (
    message !== null &&
    typeof message === "object" &&
    (message.role === "assistant" || message.role === "user") &&
    typeof message.content === "string" &&
    typeof message.timestamp === "string"
  );
}

function loadMessages() {
  try {
    const saved = window.localStorage.getItem(STORAGE_KEY);
    if (saved === null) {
      return [{ ...WELCOME_MESSAGE }];
    }

    const parsed = JSON.parse(saved);
    if (!Array.isArray(parsed) || parsed.length === 0 || !parsed.every(isValidMessage)) {
      throw new Error("Saved conversation has an invalid format.");
    }
    return parsed.slice(-MAX_MESSAGES);
  } catch (error) {
    window.setTimeout(
      () => setStatus("The saved conversation could not be loaded. A new chat is open.", true),
      0,
    );
    return [{ ...WELCOME_MESSAGE }];
  }
}

function saveMessages() {
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(messages.slice(-MAX_MESSAGES)));
  } catch (error) {
    setStatus("This browser could not save the conversation.", true);
  }
}

function formatTime(timestamp) {
  const date = new Date(timestamp);
  if (Number.isNaN(date.getTime())) {
    return "";
  }
  return new Intl.DateTimeFormat(undefined, { hour: "numeric", minute: "2-digit" }).format(date);
}

function createMessageElement(message) {
  const article = document.createElement("article");
  article.className = `message message--${message.role}`;

  const avatar = document.createElement("span");
  avatar.className = "message__avatar";
  avatar.setAttribute("aria-hidden", "true");
  avatar.textContent = message.role === "assistant" ? "V" : "Y";

  const body = document.createElement("div");
  body.className = "message__body";
  const meta = document.createElement("div");
  meta.className = "message__meta";

  const name = document.createElement("span");
  name.className = "message__name";
  name.textContent = message.role === "assistant" ? "VAMICA GPT" : "You";

  const time = document.createElement("time");
  time.className = "message__time";
  time.dateTime = message.timestamp;
  time.textContent = formatTime(message.timestamp);

  const bubble = document.createElement("div");
  bubble.className = "message__bubble";
  bubble.textContent = message.content;

  meta.append(name, time);
  body.append(meta, bubble);
  article.append(avatar, body);
  return article;
}

function renderMessages() {
  const fragment = document.createDocumentFragment();
  messages.forEach((message) => fragment.append(createMessageElement(message)));
  elements.messages.replaceChildren(fragment);

  const isFreshConversation = messages.length === 1;
  elements.welcomePanel.hidden = !isFreshConversation;
  elements.promptArea.hidden = !isFreshConversation;
  elements.conversationScroll.scrollTop = elements.conversationScroll.scrollHeight;
}

function addMessage(role, content) {
  messages.push({ role, content, timestamp: new Date().toISOString() });
  messages = messages.slice(-MAX_MESSAGES);
  renderMessages();
  saveMessages();
}

function createTypingIndicator() {
  const article = document.createElement("article");
  article.className = "message message--assistant typing";
  article.setAttribute("aria-label", "The model is generating a reply");

  const avatar = document.createElement("span");
  avatar.className = "message__avatar";
  avatar.setAttribute("aria-hidden", "true");
  avatar.textContent = "V";

  const bubble = document.createElement("div");
  bubble.className = "message__bubble";
  bubble.setAttribute("aria-hidden", "true");
  for (let index = 0; index < 3; index += 1) {
    const dot = document.createElement("span");
    dot.className = "typing__dot";
    bubble.append(dot);
  }
  article.append(avatar, bubble);
  return article;
}

async function checkModelStatus() {
  try {
    const response = await fetch("/api/status", { cache: "no-store" });
    const status = await response.json();
    if (!response.ok) {
      throw new Error(status.error || "Could not read model status.");
    }

    modelReady = status.ready;
    if (modelReady) {
      elements.modelStatus.textContent = "Model ready";
      elements.modelSummary.textContent = "Trained model loaded";
      elements.modelDetails.textContent =
        `${status.device} · best checkpoint at step ${Number(status.best_step).toLocaleString()}`;
      setStatus("Your conversation is sent to your local model.", false);
    } else {
      elements.modelStatus.textContent = "Model not trained";
      elements.modelSummary.textContent = "No checkpoint loaded";
      elements.modelDetails.textContent = "Run python train.py first";
      setStatus("Train the model with python train.py, then refresh this page.", true);
    }
  } catch (error) {
    modelReady = false;
    elements.modelStatus.textContent = "Server unavailable";
    elements.modelSummary.textContent = "Start the Python server";
    elements.modelDetails.textContent = "Run python server.py";
    setStatus("Cannot reach the model server. Start it with python server.py.", true);
  }
}

async function sendMessage(rawMessage) {
  const content = rawMessage.trim();
  if (!content || replyPending) {
    return;
  }
  if (!modelReady) {
    setStatus("No trained model is loaded. Run python train.py, start the server, then refresh.", true);
    return;
  }

  addMessage("user", content);
  elements.input.value = "";
  replyPending = true;
  elements.input.disabled = true;
  elements.sendButton.disabled = true;

  const typingIndicator = createTypingIndicator();
  elements.messages.append(typingIndicator);
  elements.conversationScroll.scrollTop = elements.conversationScroll.scrollHeight;

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ message: content }),
    });
    const result = await response.json();
    if (!response.ok) {
      throw new Error(result.error || "The model request failed.");
    }
    addMessage("assistant", result.reply);
    setStatus("Reply generated by your locally trained model.", false);
  } catch (error) {
    setStatus(error.message || "The model could not generate a reply.", true);
    addMessage("assistant", `I could not generate a reply: ${error.message || "server error"}`);
  } finally {
    typingIndicator.remove();
    replyPending = false;
    elements.input.disabled = false;
    elements.sendButton.disabled = false;
    elements.input.focus();
  }
}

elements.form.addEventListener("submit", (event) => {
  event.preventDefault();
  void sendMessage(elements.input.value);
});

elements.promptArea.addEventListener("click", (event) => {
  const button = event.target.closest("[data-prompt]");
  if (button) {
    void sendMessage(button.dataset.prompt);
  }
});

elements.newChatButton.addEventListener("click", () => {
  if (replyPending) {
    return;
  }

  if (!window.confirm("Start a new chat? This replaces the conversation saved in this browser.")) {
    return;
  }
  messages = [{ ...WELCOME_MESSAGE, timestamp: new Date().toISOString() }];
  renderMessages();
  saveMessages();
  elements.input.focus();
});

window.addEventListener("beforeinstallprompt", (event) => {
  event.preventDefault();
  installPrompt = event;
  elements.installButton.hidden = false;
});

elements.installButton.addEventListener("click", async () => {
  if (!installPrompt) {
    return;
  }
  await installPrompt.prompt();
  installPrompt = null;
  elements.installButton.hidden = true;
});

if ("serviceWorker" in navigator && window.location.protocol.startsWith("http")) {
  window.addEventListener("load", () => {
    navigator.serviceWorker.register("./service-worker.js").catch(() => {
      setStatus("Offline app files could not be cached in this browser.", true);
    });
  });
}

renderMessages();
void checkModelStatus();
