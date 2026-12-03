import { useEffect, useMemo, useState } from "react";
import { AlertCircle, Menu, Plus } from "lucide-react";
import { createConversation, deleteConversation, getConversations, getConversation, renameConversation } from "../api/conversations";
import { getDocumentSets, getMessages, sendMessageStream } from "../api/messages";
import { ApiError, getApiBaseUrl } from "../api/client";
import type { Conversation, Message, PipelineStage, RagMode, VerificationMode } from "../types/api";
import { ChatHeader } from "./ChatHeader";
import { ChatSidebar } from "./ChatSidebar";
import { MessageList } from "./MessageList";
import { MessageComposer } from "./MessageComposer";

const temporaryId = () => `temporary-${crypto.randomUUID()}`;

const LANGUAGE_LABELS: Record<string, string> = { cs: "Čeština", en: "English", de: "Deutsch", sk: "Slovenčina" };
const DEFAULT_LANGUAGE_OPTIONS = [
  { value: "auto", label: "Auto" },
  { value: "cs", label: LANGUAGE_LABELS.cs },
  { value: "en", label: LANGUAGE_LABELS.en },
];

function stored(key: string, fallback: string): string {
  try { return localStorage.getItem(key) ?? fallback; } catch { return fallback; }
}

function remember(key: string, value: string) {
  try { localStorage.setItem(key, value); } catch { /* storage unavailable */ }
}

export function ChatPage() {
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [messages, setMessages] = useState<Message[]>([]);
  const [ragMode, setRagMode] = useState<RagMode>("auto");
  const [verificationMode, setVerificationMode] = useState<VerificationMode>("auto");
  const [language, setLanguage] = useState(() => stored("rag.language", "auto"));
  const [docSet, setDocSet] = useState(() => stored("rag.docSet", "all"));
  const [languageOptions, setLanguageOptions] = useState(DEFAULT_LANGUAGE_OPTIONS);
  const [docSetOptions, setDocSetOptions] = useState([{ value: "all", label: "All" }]);
  const [stages, setStages] = useState<PipelineStage[]>([]);
  const [input, setInput] = useState("");
  const [isLoading, setIsLoading] = useState(true);
  const [isSending, setIsSending] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [isSidebarOpen, setIsSidebarOpen] = useState(false);

  const selectedConversation = useMemo(
    () => conversations.find((conversation) => conversation.id === selectedId) ?? null,
    [conversations, selectedId],
  );

  useEffect(() => {
    void loadConversations();
    void loadDocumentSets();
  }, []);

  async function loadDocumentSets() {
    try {
      const available = await getDocumentSets();
      if (available.languages.length > 0) {
        setLanguageOptions([
          { value: "auto", label: "Auto" },
          ...available.languages.map(({ code }) => ({ value: code, label: LANGUAGE_LABELS[code] ?? code })),
        ]);
      }
      setDocSetOptions([{ value: "all", label: "All" }, ...available.doc_sets.map(({ name }) => ({ value: name, label: name }))]);
      if (!available.doc_sets.some(({ name }) => name === docSet)) changeDocSet("all");
    } catch {
      // Selectors keep their defaults when the index cannot be inspected.
    }
  }

  function changeLanguage(value: string) { setLanguage(value); remember("rag.language", value); }
  function changeDocSet(value: string) { setDocSet(value); remember("rag.docSet", value); }

  async function loadConversations() {
    setIsLoading(true);
    try {
      const loaded = await getConversations();
      setConversations(loaded);
      if (loaded[0]) await selectConversation(loaded[0].id, loaded);
    } catch (reason) {
      setError(toUserError(reason));
    } finally {
      setIsLoading(false);
    }
  }

  async function selectConversation(id: string, available = conversations) {
    setSelectedId(id);
    setIsSidebarOpen(false);
    setError(null);
    try {
      const detail = await getConversation(id);
      const loadedMessages = detail.messages ?? await getMessages(id);
      setMessages(loadedMessages);
      setConversations(available.map((conversation) => conversation.id === id ? { ...conversation, ...detail } : conversation));
    } catch (reason) {
      setMessages([]);
      setError(toUserError(reason));
    }
  }

  async function handleCreate() {
    setError(null);
    try {
      const conversation = await createConversation();
      setConversations((current) => [conversation, ...current]);
      setSelectedId(conversation.id);
      setMessages([]);
      setIsSidebarOpen(false);
    } catch (reason) {
      setError(toUserError(reason));
    }
  }

  async function handleRename(id: string, title: string) {
    try {
      const updated = await renameConversation(id, title);
      setConversations((current) => current.map((conversation) => conversation.id === id ? { ...conversation, ...updated } : conversation));
    } catch (reason) {
      setError(toUserError(reason));
    }
  }

  async function handleDelete(id: string) {
    if (!window.confirm("Delete this conversation? This cannot be undone.")) return;
    try {
      await deleteConversation(id);
      const remaining = conversations.filter((conversation) => conversation.id !== id);
      setConversations(remaining);
      if (id === selectedId) {
        setSelectedId(null);
        setMessages([]);
        if (remaining[0]) await selectConversation(remaining[0].id, remaining);
      }
    } catch (reason) {
      setError(toUserError(reason));
    }
  }

  async function handleSend(content: string) {
    if (!selectedId || isSending) return;
    const conversationId = selectedId;
    const optimisticMessage: Message = {
      id: temporaryId(), conversation_id: conversationId, role: "user", content,
      created_at: new Date().toISOString(),
    };
    setMessages((current) => [...current, optimisticMessage]);
    setInput("");
    setIsSending(true);
    setStages([]);
    setError(null);
    try {
      const response = await sendMessageStream(
        conversationId,
        { content, rag_mode: ragMode, verification_mode: verificationMode, language, doc_set: docSet },
        (stage) => setStages((current) => [...current, stage]),
      );
      setMessages((current) => [...current.filter((message) => message.id !== optimisticMessage.id), response.message]);
      await selectConversation(conversationId);
    } catch (reason) {
      setError(toUserError(reason));
    } finally {
      setIsSending(false);
      setStages([]);
    }
  }

  return (
    <div className="app-shell">
      <ChatSidebar conversations={conversations} selectedId={selectedId} isOpen={isSidebarOpen} onCreate={handleCreate} onSelect={selectConversation} onRename={handleRename} onDelete={handleDelete} onClose={() => setIsSidebarOpen(false)} />
      {isSidebarOpen && <button className="sidebar-backdrop" aria-label="Close navigation" onClick={() => setIsSidebarOpen(false)} />}
      <main className="chat-panel">
        <button className="mobile-menu" aria-label="Open conversations" onClick={() => setIsSidebarOpen(true)}><Menu size={20} /></button>
        {!selectedConversation ? (
          <div className="welcome-state"><div className="welcome-mark"><Plus size={23} /></div><h1>Start a focused conversation</h1><p>Your conversations and messages are loaded from the RAG service.</p><button className="primary-button" onClick={handleCreate}><Plus size={17} /> New conversation</button><small>API: {getApiBaseUrl()}</small></div>
        ) : (
          <>
            <ChatHeader conversation={selectedConversation} onRename={handleRename} />
            {error && <div className="error-banner" role="alert"><AlertCircle size={17} /><span>{error}</span></div>}
            <MessageList messages={messages} isLoading={isLoading} isSending={isSending} stages={stages} />
            <MessageComposer value={input} onChange={setInput} onSend={handleSend} disabled={isSending} ragMode={ragMode} verificationMode={verificationMode} onRagModeChange={setRagMode} onVerificationModeChange={setVerificationMode} language={language} languageOptions={languageOptions} onLanguageChange={changeLanguage} docSet={docSet} docSetOptions={docSetOptions} onDocSetChange={changeDocSet} />
          </>
        )}
      </main>
    </div>
  );
}

function toUserError(reason: unknown): string {
  if (reason instanceof ApiError) return reason.message;
  return "Something went wrong. Check the backend connection and try again.";
}